from damiao_can import CANHelper
from g7_openarm_hardware.config import config

def main() -> None:
    for iface in [config.base_can, config.left_arm_can, config.right_arm_can]:
        print(f"Initializing CAN interface {iface}...")
        helper = CANHelper(iface)
        helper.set_down()
        helper.set_bitrate(1_000_000, 5_000_000, config.can_fd)
        helper.set_up()
    print("All CAN interfaces initialized.")

if __name__ == "__main__":
    main()