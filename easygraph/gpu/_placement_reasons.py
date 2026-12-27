"""Explain an empty selection using the exact admission snapshot, without probing again."""

# Keep the wire format unchanged. Saved plans already carry an English reason.
# Render only known translations. Imported free text is displayed separately.
OFFLINE = "Offline snapshot (idle GPUs only). "

_MESSAGES = {
    "hidden": (
        "No GPUs are visible in this inventory.",
        "这份设备清单中没有可见的 GPU。",
    ),
    "scope": (
        "No visible GPU is in the current selection.",
        "当前指定的范围里没有可见的 GPU。",
    ),
    "runtime": (
        "The inventory reports no CuPy runtime.",
        "设备清单显示采集环境未提供 CuPy。",
    ),
    "processes": (
        "Every GPU in scope has a compute process. Wait for an idle GPU.",
        "范围内每张卡都有计算进程，请等有卡空闲后再试。",
    ),
    "activity": (
        "GPU or memory activity exceeds the idle threshold on every GPU in scope.",
        "范围内每张卡的计算或显存读写活动率都超过空闲阈值。",
    ),
    "reserved": (
        "Each GPU in scope has less than 95% of usable VRAM free.",
        "范围内每张卡的可用显存空闲比例都低于 95%，未达到空闲标准。",
    ),
    "busy": (
        "Every GPU in scope is busy according to the idle checks.",
        "根据进程、利用率和显存读数，范围内没有空闲的卡。",
    ),
    "unreported": (
        "Idle status is unknown. Capture process counts, GPU activity and free VRAM.",
        "空闲状态未知。请重新采集计算进程数、GPU 利用率和剩余显存。",
    ),
    "unsupported": (
        "No GPU passed the support and availability checks.",
        "没有卡同时满足运行要求和可用条件。",
    ),
    "mixed": (
        "No eligible GPU. Check support, activity and missing device readings.",
        "没有可用卡。请核对各卡的支持状态、占用情况和缺失的读数。",
    ),
    "memory": (
        "No eligible group has enough free VRAM for this request.",
        "有卡通过了可用性检查，但没有一组能提供本次任务所需的显存。",
    ),
    "no_group": (
        "No group satisfies the requested placement constraints.",
        "没有满足本次选卡条件的组合。",
    ),
}


def unavailable(inventory, allowed, eligible):
    if eligible:
        return f"Only {eligible} GPU(s) passed the availability checks."
    if not inventory.devices:
        return _MESSAGES["hidden"][0]
    cards = [d for d in inventory.devices if allowed is None or d.id in allowed]
    if not cards:
        return _MESSAGES["scope"][0]
    if getattr(inventory, "cupy", None) is False:
        return _MESSAGES["runtime"][0]
    if all(d.compute_processes for d in cards):
        return _MESSAGES["processes"][0]
    states = {d.idle for d in cards}
    if states == {False}:
        if all(
            d.idle_reason in ("GPU activity above 5%", "memory I/O above 5%")
            for d in cards
        ):
            return _MESSAGES["activity"][0]
        if all(d.idle_reason == "under 95% of usable VRAM free" for d in cards):
            return _MESSAGES["reserved"][0]
        return _MESSAGES["busy"][0]
    if states == {None}:
        return _MESSAGES["unreported"][0]
    return _MESSAGES["unsupported" if states == {True} else "mixed"][0]


def unfit(has_width):
    return _MESSAGES["memory" if has_width else "no_group"][0]


def localized(reason):
    if isinstance(reason, str):
        for pair in _MESSAGES.values():
            if reason in (pair[0], OFFLINE + pair[0]):
                return pair
    return ("No eligible group was selected.", "本次没有选出可用卡组。")
