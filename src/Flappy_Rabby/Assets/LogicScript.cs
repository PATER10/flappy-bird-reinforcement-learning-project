using UnityEngine;
using UnityEngine.UI;
using UnityEngine.SceneManagement;

public class LogicScript : MonoBehaviour
{
    public int playerScore;
    public Text scoreText;
    public Text bestScoreText;
    public GameObject gameOverScreen;
    public GameObject startScreen;

    [Header("Stan gry")]
    public bool isGameStarted = false;
    public bool isGameOver = false;
    public bool isAgentMode = false;

    [Header("Progresja trudności (do 100 lvl)")]
    public float baseMoveSpeed = 10f;
    public float speedPerPointAfter10 = 0.05f;
    public float maxMoveSpeed = 15f;

    private int highScore = 0;

    void Start()
    {
        highScore = PlayerPrefs.GetInt("HighScore", 0);
        UpdateBestScoreUI();

        if (isAgentMode)
        {
            StartGame();
        }
        else if (startScreen != null)
        {
            startScreen.SetActive(true);
        }
    }

    public void StartGame()
    {
        isGameStarted = true;
        if (startScreen != null)
        {
            startScreen.SetActive(false);
        }
    }

    public float GetCurrentMoveSpeed()
    {
        if (playerScore <= 10)
            return baseMoveSpeed;

        float extraSpeed = (playerScore - 10) * speedPerPointAfter10;
        return Mathf.Min(maxMoveSpeed, baseMoveSpeed + extraSpeed);
    }

    public float GetGapShrinkAmount()
    {
        if (playerScore >= 75) return 7.5f;
        if (playerScore >= 50) return 6.0f;
        if (playerScore >= 25) return 3.0f;
        return 0f;
    }

    [ContextMenu("Increase score")]
    public void addScore(int scoreToAdd)
    {
        if (isGameOver) return;

        playerScore += scoreToAdd;
        scoreText.text = playerScore.ToString();

        // Aktualizacja rekordu w czasie rzeczywistym po pobiciu wyniku
        if (playerScore > highScore)
        {
            highScore = playerScore;
            PlayerPrefs.SetInt("HighScore", highScore);
            PlayerPrefs.Save();
            UpdateBestScoreUI();
        }
    }

    void UpdateBestScoreUI()
    {
        if (bestScoreText != null)
        {
            bestScoreText.text = "Best: " + highScore.ToString();
        }
    }

    [ContextMenu("Reset High Score")]
    public void ResetHighScore()
    {
        PlayerPrefs.DeleteKey("HighScore");
        highScore = 0;
        UpdateBestScoreUI();
    }

    public void restartGame()
    {
        SceneManager.LoadScene(SceneManager.GetActiveScene().name);
    }

    public void GameOver()
    {
        if (isGameOver) return;

        isGameOver = true;
        if (gameOverScreen != null)
            gameOverScreen.SetActive(true);
    }
}