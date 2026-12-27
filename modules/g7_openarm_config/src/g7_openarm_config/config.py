"""Shared DDS settings for the G7 robot network (hardware, controllers and simulation)."""

DEFAULT_DOMAIN_ID = 0
DEFAULT_INTERFACE = "enx7cc2c65314b0"
INTERFACE_ENV = "G7_DDS_INTERFACE"


class Topics:
    """DDS wire names shared by publishers and subscribers on the robot domain."""

    lowstate = "rt/lowstate"
    lowcmd = "rt/lowcmd"
    imustate = "rt/imustate"
    odom = "rt/odom"
    target = "rt/target"
    wbclowcmd = "rt/wbclowcmd"
    wbctarget = "rt/wbctarget"  # the Target the WBC follows, whatever source sent it
    policytarget = "rt/policytarget"  # the Target of the policy, before any correction
    vrjoy = "rt/vrjoy"
    mocap = "rt/mocap"
    ui_request = "rt/ui/request"
    ui_response = "rt/ui/response"

    @staticmethod
    def operator_prefix(session: str) -> str:
        return f"rt/operator_{session}"

    @staticmethod
    def operator_target(prefix: str, source: str) -> str:
        return f"{prefix}/{source}"

    @staticmethod
    def operator_wbc(prefix: str) -> str:
        return f"{prefix}/wbc"

    @staticmethod
    def operator_joy(prefix: str) -> str:
        return f"{prefix}/joy"
