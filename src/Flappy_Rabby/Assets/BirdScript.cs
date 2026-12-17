using UnityEngine;
using UnityEngine.InputSystem;

public class BirdScript : MonoBehaviour
{
    public Rigidbody2D myRigidbody;
    public float flapStrength;
    public LogicScript logic;
    public bool birdIsAlive = true;

    [Header("Grafiki królika")]
    public SpriteRenderer spriteRenderer;
    public Sprite rabbitNeutral;
    public Sprite rabbitUp;
    public Sprite rabbitDown;
    public float velocityThreshold = 1.5f;

    private float defaultGravity;
    private float screenLimitY;

    void Start()
    {
        logic = GameObject.FindGameObjectWithTag("Logic").GetComponent<LogicScript>();
        if (spriteRenderer == null)
            spriteRenderer = GetComponent<SpriteRenderer>();

        defaultGravity = myRigidbody.gravityScale;
        if (!logic.isGameStarted)
        {
            myRigidbody.gravityScale = 0f;
            myRigidbody.linearVelocity = Vector2.zero;
        }

        screenLimitY = Camera.main.orthographicSize + 0.5f;
    }

    void Update()
    {
        if (Keyboard.current != null && Keyboard.current.upArrowKey.wasPressedThisFrame && birdIsAlive)
        {
            if (!logic.isGameStarted)
            {
                logic.StartGame();
                myRigidbody.gravityScale = defaultGravity;
            }

            Debug.Log("zmienna birdIsAlive= " + birdIsAlive);
            myRigidbody.linearVelocity = Vector2.up * flapStrength;
        }

        if (birdIsAlive && logic.isGameStarted && Mathf.Abs(transform.position.y) > screenLimitY)
        {
            Die();
        }

        UpdateRabbitSprite();
    }

    private void OnCollisionEnter2D(Collision2D collision)
    {
        if (!birdIsAlive) return;

        Debug.Log("Ptak zderzyl sie z: " + collision.gameObject.name);
        Die();
    }

    void Die()
    {
        birdIsAlive = false;
        logic.GameOver();

        Collider2D col = GetComponent<Collider2D>();
        if (col != null)
            col.enabled = false;
    }

    void UpdateRabbitSprite()
    {
        float verticalSpeed = myRigidbody.linearVelocity.y;

        if (verticalSpeed > velocityThreshold)
        {
            spriteRenderer.sprite = rabbitUp;
        }
        else if (verticalSpeed < -velocityThreshold)
        {
            spriteRenderer.sprite = rabbitDown;
        }
        else
        {
            spriteRenderer.sprite = rabbitNeutral;
        }
    }
    // Wywoływane przez RLTcpServer przy akcji = 1
    public void AgentFlap()
    {
        if (!birdIsAlive) return;

        if (!logic.isGameStarted)
        {
            logic.StartGame();
            myRigidbody.gravityScale = defaultGravity;
        }

        myRigidbody.linearVelocity = Vector2.up * flapStrength;
    }
}