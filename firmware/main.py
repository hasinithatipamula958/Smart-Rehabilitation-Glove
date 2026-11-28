from machine import Pin, ADC, PWM, I2C
import sys, select, time, struct

# --- 1. ANALOG SENSORS (sEMG, Flex, FSR) ---
semg_adc = ADC(26)  # GP26: sEMG Muscle Sensor
flex_adc = ADC(27)  # GP27: Flexible Bend Sensor
fsr_adc  = ADC(28)  # GP28: Fingertip FSR Sensor

# --- 2. I2C IMU (MPU-6050 6-Axis Motion Sensor) ---
i2c = I2C(0, sda=Pin(0), scl=Pin(1), freq=400000)
MPU_ADDR = 0x68
try:
    i2c.writeto_mem(MPU_ADDR, 0x6B, b'\x00')  # Wake up MPU-6050
    imu_connected = True
except Exception:
    imu_connected = False

# --- 3. ACTUATORS (Simulating Servo / Linear Actuators) ---
servo1 = PWM(Pin(14))
servo2 = PWM(Pin(15))
servo1.freq(50)
servo2.freq(50)

def set_servo_angle(servo, angle):
    angle = max(0, min(110, angle))
    duty = int(1638 + (angle / 180.0) * (8192 - 1638))
    servo.duty_u16(duty)

def read_imu_motion():
    if not imu_connected:
        return 1.0
    data = i2c.readfrom_mem(MPU_ADDR, 0x3B, 6)
    ax, ay, az = struct.unpack('>hhh', data)
    # Return normalized acceleration magnitude
    return ((ax/16384.0)**2 + (ay/16384.0)**2 + (az/16384.0)**2) ** 0.5

# --- 4. THRESHOLDS & STATE VARIABLES ---
target_aperture = 25      # Pre-shape angle from YOLOv8n
SEMG_INTENT_MIN = 20000   # Muscle contraction threshold to start grasp
SEMG_FATIGUE_MAX = 55000  # Simulated fatigue / spasm overload limit
FSR_FORCE_MAX   = 48000   # Fingertip max safe pressure limit

print("=== SMART REHAB GLOVE (PICO W) INITIALIZED ===")
print("Type pixel width (e.g. 150) in Serial Monitor to simulate YOLOv8n...")

while True:
    semg_val = semg_adc.read_u16()
    flex_val = flex_adc.read_u16()
    fsr_val  = fsr_adc.read_u16()
    motion_g = read_imu_motion()

    # PHASE 4: PROTECT (Safety Cutoff for Muscle Fatigue or Over-Squeezing)
    if fsr_val > FSR_FORCE_MAX or semg_val > SEMG_FATIGUE_MAX:
        set_servo_angle(servo1, 0)
        set_servo_angle(servo2, 0)
        print(f"PROTECT: Releasing tension! (FSR={fsr_val}, sEMG={semg_val})")
        time.sleep(0.2)
        continue

    # PHASE 1: SEE (Receive Bounding Box Width from Python YOLOv8n via USB Serial)
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline().strip()
        if line.isdigit():
            px_width = int(line)
            target_aperture = max(10, min(80, int((px_width - 50) * 70 / 250) + 10))
            print(f"SEE (YOLOv8n): Object width {px_width}px -> Pre-shape {target_aperture} deg")

    # PHASE 2 & 3: SENSE & ADJUST (Fuse sEMG Intent + Flex Angle + IMU Motion)
    bend_angle = int((flex_val / 65535) * 90)
    hand_moving = motion_g > 0.8  # Confirms active reach/hold posture

    if semg_val > SEMG_INTENT_MIN and hand_moving:
        # Assist-as-needed: close smoothly beyond pre-shape angle
        assist_angle = max(target_aperture, bend_angle + 20)
        set_servo_angle(servo1, assist_angle)
        set_servo_angle(servo2, assist_angle)
        print(f"ADJUST: Assisting grasp -> {assist_angle} deg | sEMG={semg_val} | Flex={bend_angle} deg")
    else:
        # Hold pre-shaped opening aperture ready for object
        set_servo_angle(servo1, target_aperture)
        set_servo_angle(servo2, target_aperture)

    time.sleep(0.08)
