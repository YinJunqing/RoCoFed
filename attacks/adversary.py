class Adversary:

    def __init__(self, adversary_list, adversary_id=None):
        self.adversary_id = adversary_id
        self.adversary_list = adversary_list

    def poison(self, *args, **kwargs):
        pass

    def modify_updates(self, *args, **kwargs):
        pass

    def mod_data(self, *args, **kwargs):
        pass
