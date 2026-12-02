class ABTest:
    def __init__(self, group_a, group_b):
        self.group_a = group_a
        self.group_b = group_b

    def build_model(self):
        raise NotImplementedError

    def evaluate(self):
        raise NotImplementedError
