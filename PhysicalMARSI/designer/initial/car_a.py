def step(time_s, message, age_s, force_n):
    if message is None:
        return 0, 0
    ax, bx, cargo, lateral = message
    speed = min(4, 70 * (.25 - cargo)) - 40 * (ax - bx)
    return speed, speed
