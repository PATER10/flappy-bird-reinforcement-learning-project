using UnityEngine;

public class PipeMoveScript : MonoBehaviour
{
    public float moveSpeed = 5f;
    public float deadZone = -45f;
    private LogicScript logic;

    void Start()
    {
        logic = FindFirstObjectByType<LogicScript>();
    }

    void Update()
    {
        if (logic != null && (!logic.isGameStarted || logic.isGameOver))
            return;

        if (logic != null)
        {
            moveSpeed = logic.GetCurrentMoveSpeed();
        }

        transform.position = transform.position + (Vector3.left * moveSpeed) * Time.deltaTime;

        if (transform.position.x < deadZone)
        {
            Destroy(gameObject);
        }
    }
}