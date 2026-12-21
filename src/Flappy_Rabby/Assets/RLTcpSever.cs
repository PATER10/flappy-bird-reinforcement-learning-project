using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;
using UnityEngine.SceneManagement;

public class RLTcpServer : MonoBehaviour
{
    public static RLTcpServer Instance;

    [Header("Konfiguracja TCP i szybkości treningu")]
    public int port = 5005;
    public float simulationSpeed = 25f; // Szybka symulacja (25x)
    public int actionRepeat = 4;
    public bool hideRendering = true;   // Wyłącza rysowanie obrazu (10x szybciej; odznacz, by podejrzeć)

    [Header("Normalizacja obserwacji")]
    public float pipeHalfWidth = 2.14f;
    public float pipeSpacing = 22f;
    public float maxFlapVelocity = 20f;

    [Header("Funkcja nagrody")]
    public float centeringWeight = 0.15f;

    private TcpListener tcpListener;
    private TcpClient connectedClient;
    private StreamWriter writer;
    private Thread listenerThread;
    private volatile bool isRunning = false;

    private readonly ConcurrentQueue<string> commandQueue = new ConcurrentQueue<string>();

    private LogicScript logic;
    private BirdScript bird;
    private Rigidbody2D birdRb;
    private int lastScore = 0;
    private int physicsStepsRemaining = 0;

    void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }

        Instance = this;
        DontDestroyOnLoad(gameObject);

        // Maksymalna wydajność CPU i działanie w tle bez limitu FPS
        Application.runInBackground = true;
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        Time.maximumDeltaTime = 0.5f;
        Time.timeScale = 0f;

        SceneManager.sceneLoaded += OnSceneLoaded;
        StartServer();
    }

    void Start()
    {
        BindSceneReferences();
    }

    void OnSceneLoaded(Scene scene, LoadSceneMode mode)
    {
        BindSceneReferences();
        StartCoroutine(SendInitialStateAfterSpawn());
    }

    void BindSceneReferences()
    {
        logic = FindFirstObjectByType<LogicScript>();
        bird = FindFirstObjectByType<BirdScript>();
        if (bird != null)
            birdRb = bird.GetComponent<Rigidbody2D>();

        if (logic != null)
        {
            logic.isAgentMode = true;
            logic.StartGame();
        }

        lastScore = 0;
        physicsStepsRemaining = 0;
    }

    IEnumerator SendInitialStateAfterSpawn()
    {
        Time.timeScale = 1f;
        yield return null;
        Time.timeScale = 0f;

        SendStateJson(0f, false);
    }

    void StartServer()
    {
        isRunning = true;
        listenerThread = new Thread(ListenForClients);
        listenerThread.IsBackground = true;
        listenerThread.Start();
        Debug.Log($"[RLTcpServer] Nasłuchiwanie na porcie {port}...");
    }

    void ListenForClients()
    {
        try
        {
            tcpListener = new TcpListener(IPAddress.Loopback, port);
            tcpListener.Start();

            while (isRunning)
            {
                TcpClient client = tcpListener.AcceptTcpClient();
                client.NoDelay = true;
                connectedClient = client;
                writer = new StreamWriter(client.GetStream()) { AutoFlush = true };
                Debug.Log("[RLTcpServer] Połączono z agentem Python!");

                using (StreamReader reader = new StreamReader(client.GetStream()))
                {
                    while (isRunning && client.Connected)
                    {
                        string line = reader.ReadLine();
                        if (line == null) break;
                        commandQueue.Enqueue(line.Trim());
                    }
                }

                Debug.Log("[RLTcpServer] Rozłączono klienta Python.");
            }
        }
        catch (Exception e)
        {
            if (isRunning)
                Debug.LogWarning($"[RLTcpServer] Wyjątek gniazda: {e.Message}");
        }
    }

    void Update()
    {
        // Przełączanie podglądu na żywo w trakcie treningu
        if (Camera.main != null && Camera.main.enabled == hideRendering)
        {
            Camera.main.enabled = !hideRendering;
        }

        if (physicsStepsRemaining > 0) return;

        if (commandQueue.TryDequeue(out string cmd))
        {
            if (cmd == "RESET")
            {
                Time.timeScale = 0f;
                SceneManager.LoadScene(SceneManager.GetActiveScene().name);
            }
            else if (cmd == "0" || cmd == "1")
            {
                if (cmd == "1" && bird != null)
                {
                    bird.AgentFlap();
                }

                physicsStepsRemaining = actionRepeat;
                Time.timeScale = simulationSpeed;
            }
        }
    }

    void FixedUpdate()
    {
        if (physicsStepsRemaining <= 0) return;

        physicsStepsRemaining--;

        bool isGameOver = (logic != null && logic.isGameOver);
        if (isGameOver || physicsStepsRemaining == 0)
        {
            physicsStepsRemaining = 0;
            Time.timeScale = 0f;

            GetNormalizedObservation(out float normBirdY, out _, out _, out float normGapY);
            float verticalError = Mathf.Abs(normBirdY - normGapY);
            float reward = 0.1f - centeringWeight * verticalError;
            bool done = false;

            if (logic != null)
            {
                if (logic.isGameOver)
                {
                    reward = -100f;
                    done = true;
                }
                else if (logic.playerScore > lastScore)
                {
                    reward = 10f;
                    lastScore = logic.playerScore;
                    if (logic.playerScore >= 100)
                    {
                        done = true;
                    }
                }
            }

            SendStateJson(reward, done);
        }
    }

    void GetNormalizedObservation(out float normBirdY, out float normBirdVel, out float normDistX, out float normGapY)
    {
        float screenHeight = Camera.main != null ? Camera.main.orthographicSize : 10f;
        float birdY = bird != null ? bird.transform.position.y : 0f;
        float birdVel = birdRb != null ? birdRb.linearVelocity.y : 0f;

        float birdX = bird != null ? bird.transform.position.x : 0f;
        float minDistX = 100f; // Duży zasięg początkowy, aby widzieć pierwszą rurę od startu (X = 27.53)
        float targetGapY = 0f;

        PipeMoveScript[] pipes = FindObjectsByType<PipeMoveScript>(FindObjectsSortMode.None);
        foreach (var p in pipes)
        {
            float distToRightEdge = (p.transform.position.x + pipeHalfWidth) - birdX;
            if (distToRightEdge >= 0f && distToRightEdge < minDistX)
            {
                minDistX = distToRightEdge;
                targetGapY = p.transform.position.y;
            }
        }

        if (minDistX > 50f) minDistX = pipeSpacing;

        normBirdY = birdY / screenHeight;
        normBirdVel = birdVel / maxFlapVelocity;
        normDistX = minDistX / pipeSpacing;
        normGapY = targetGapY / screenHeight;
    }

    void SendStateJson(float reward, bool done)
    {
        if (writer == null || connectedClient == null || !connectedClient.Connected)
            return;

        GetNormalizedObservation(out float normBirdY, out float normBirdVel, out float normDistX, out float normGapY);
        int score = logic != null ? logic.playerScore : 0;

        string json = string.Format(
            CultureInfo.InvariantCulture,
            "{{\"state\":[{0:F5},{1:F5},{2:F5},{3:F5}],\"reward\":{4:F2},\"done\":{5},\"score\":{6}}}",
            normBirdY, normBirdVel, normDistX, normGapY, reward, done ? "true" : "false", score
        );

        try
        {
            writer.WriteLine(json);
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[RLTcpServer] Błąd wysyłania: {e.Message}");
        }
    }

    void OnDestroy()
    {
        if (Instance == this)
        {
            isRunning = false;
            SceneManager.sceneLoaded -= OnSceneLoaded;
            tcpListener?.Stop();
            connectedClient?.Close();
        }
    }
}