using UnityEngine;

public class PipeSpawner : MonoBehaviour
{
    public GameObject pipe;
    public float pipeHorizontalSpacing = 10f;
    public float heightOffset = 3.2f;

    [Header("Nazwy obiektów wewnątrz Pipe.prefab")]
    public string topPipeChildName = "Top Pipe";
    public string bottomPipeChildName = "Bottom Pipe";

    private float timer = 0f;
    private LogicScript logic;
    private bool firstPipeSpawned = false;

    void Start()
    {
        logic = GameObject.FindGameObjectWithTag("Logic").GetComponent<LogicScript>();
    }

    void Update()
    {
        if (logic == null || !logic.isGameStarted || logic.isGameOver)
            return;

        if (!firstPipeSpawned)
        {
            spawnPipe();
            firstPipeSpawned = true;
            return;
        }

        float currentSpawnRate = pipeHorizontalSpacing / logic.GetCurrentMoveSpeed();

        if (timer < currentSpawnRate)
        {
            timer += Time.deltaTime;
        }
        else
        {
            spawnPipe();
            timer = 0f;
        }
    }

    void spawnPipe()
    {
        float lowestPoint = transform.position.y - heightOffset;
        float highestPoint = transform.position.y + heightOffset;

        GameObject newPipe = Instantiate(
            pipe,
            new Vector3(transform.position.x, Random.Range(lowestPoint, highestPoint), 0),
            transform.rotation
        );

        // Zwężenie szczeliny na progach 25, 50 i 75 punktów
        float shrink = logic.GetGapShrinkAmount();
        if (shrink > 0f)
        {
            Transform topPipe = newPipe.transform.Find(topPipeChildName);
            Transform bottomPipe = newPipe.transform.Find(bottomPipeChildName);

            if (topPipe != null && bottomPipe != null)
            {
                topPipe.localPosition += Vector3.down * (shrink / 2f);
                bottomPipe.localPosition += Vector3.up * (shrink / 2f);
            }
        }
    }
}