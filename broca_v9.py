"""Read-only Russian realization. Only a speech act and public steps enter here."""
from mind_v8 import Mind


class Broca:
    def __init__(self, tokens):
        self.tokens = tokens

    def read(self, context):
        return self.tokens.get(context)

    speak = Mind.speak

    def render(self, intent, steps):
        if intent!='plan':
            return self.speak((intent,))
        parts = [self.speak(signal) for a,y in steps
                 for signal in (('motor',a),('sensor',y))]
        if not parts or not all(parts):
            return self.speak(('unknown',))
        return ' '.join(parts)
