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


    // Start is called once before the first execution of Update after the MonoBehaviour is created
    void Start()
    {
        logic = GameObject.FindGameObjectWithTag("Logic").GetComponent<LogicScript>();
        if (spriteRenderer == null)
            spriteRenderer = GetComponent<SpriteRenderer>();
    }

    // Update is called once per frame
    void Update()
    {
        if (Keyboard.current != null && Keyboard.current.upArrowKey.wasPressedThisFrame && birdIsAlive)
        {

            Debug.Log("zmienna birdIsAlive= " + birdIsAlive);
            myRigidbody.linearVelocity = Vector2.up * flapStrength;
        }

        UpdateRabbitSprite();
    }

    private void OnCollisionEnter2D(Collision2D collision)
    {
        Debug.Log("Ptak zderzyl sie z: " + collision.gameObject.name);

        logic.gameOver();
        birdIsAlive = false;
    }

    void UpdateRabbitSprite()
    {
        // Unity 6 korzysta z linearVelocity.y (w starszych wersjach było velocity.y)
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
}
