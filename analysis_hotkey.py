"""Обновление снимка по одиночному нажатию Command в macOS."""


SHORTCUT_LABEL = '⌘'


class RefreshHotkey:
    def __init__(self):
        try:
            import Quartz
        except ImportError as error:
            raise OSError('Quartz недоступен') from error

        self.quartz = Quartz
        self.other_modifiers = (Quartz.kCGEventFlagMaskShift | Quartz.kCGEventFlagMaskControl
                                | Quartz.kCGEventFlagMaskAlternate | Quartz.kCGEventFlagMaskSecondaryFn)
        self.click_or_key_events = (Quartz.kCGEventKeyDown, Quartz.kCGEventLeftMouseDown,
                                    Quartz.kCGEventRightMouseDown, Quartz.kCGEventOtherMouseDown)
        self.previous_state = self.read_state()
        self.command_only = False

    def read_state(self):
        quartz = self.quartz
        session = quartz.kCGEventSourceStateCombinedSessionState
        flags = quartz.CGEventSourceFlagsState(session)
        modifier_count = quartz.CGEventSourceCounterForEventType(session, quartz.kCGEventFlagsChanged)
        activity = tuple(quartz.CGEventSourceCounterForEventType(session, event)
                         for event in self.click_or_key_events)
        return flags, modifier_count, activity

    def take_request(self):
        previous_flags, previous_modifiers, previous_activity = self.previous_state
        self.previous_state = flags, modifier_count, activity = self.read_state()

        command = self.quartz.kCGEventFlagMaskCommand
        was_down = bool(previous_flags & command)
        is_down = bool(flags & command)
        modifier_changes = (modifier_count - previous_modifiers) % (1 << 32)
        interrupted = (activity != previous_activity or bool(flags & self.other_modifiers)
                       or modifier_changes > int(was_down != is_down))
        if interrupted:
            self.command_only = False
        elif is_down and not was_down:
            self.command_only = True

        if not is_down:
            request = was_down and self.command_only
            self.command_only = False
            return request
        return False
