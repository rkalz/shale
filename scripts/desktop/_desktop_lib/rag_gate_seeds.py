"""Non-eval conversational seed utterances for build_rag_gate_data.py."""

BANTER_BASE = [
    "hi", "hello", "hey there", "good morning", "good evening", "good night",
    "thanks a lot", "thank you", "appreciate it", "okay", "sounds good", "got it",
    "cool", "nice", "awesome", "sweet", "fair enough", "makes sense", "no worries",
    "bye", "see you later", "talk soon", "nah", "yeah", "nope", "yep", "sure thing",
    "hmm", "wait a second", "hold on", "never mind", "just kidding", "lol", "haha",
    "for real", "no way", "oh really", "i see", "same here", "me too", "not much",
    "that sounds wild", "pretty cool", "not bad", "could be better", "im tired",
    "feeling good today", "bored right now", "just chilling", "whats up",
    "how are you doing", "how is your day", "ready to chat", "can we talk",
    "be honest", "what do you think", "go ahead", "try again", "keep going",
    "give me a hint", "surprise me", "flip a coin", "take a guess", "your call",
    "you decide", "be decisive", "im confused", "hang on", "say that again",
    "wait what happened", "i lost track", "my mistake", "all good", "sounds fun",
    "for sure", "ya think", "no kidding", "take a wild guess", "are you kidding",
    "what gives", "beats me", "who knows", "say what", "thats crazy",
    "my bad", "you bet", "wait really", "go figure", "you serious",
    "guess what", "come on", "tell me", "not really", "kind of",
    "sort of", "fair play", "good call", "wild stuff", "true that",
]

MEMORY_META_BASE = [
    "what did we discuss so far", "can you summarize our chat",
    "what was my previous message", "remind me what i asked earlier",
    "do you recall the topic we started with", "repeat back my last question",
    "what have we talked about today", "which question did i ask first",
    "can you list the things i brought up", "go back to what i mentioned before",
    "what was the second thing i said", "did i already tell you my preference",
    "restate the prompt i just gave you", "how many turns have we had so far",
    "summarize everything in this thread", "recap this conversation in one line",
    "what did i just tell you", "you forgot what i said earlier",
    "look back at the start of our chat", "refer to my earlier comment",
    "can you remember our discussion", "tell me what i wanted to talk about",
    "which topic did i bring up first", "repeat what i typed above",
    "what did i mention two messages ago", "check our conversation history",
]

IDENTITY_BASE = [
    "who are you", "what are you", "what should i call you", "introduce yourself",
    "describe yourself in one sentence", "are you an artificial intelligence",
    "are you a local model", "how do you run on a pc", "where do you run",
    "do you use the cloud", "do you have internet access", "are you connected online",
    "who designed you", "who developed your architecture", "how were you trained",
    "what kind of language model are you", "what makes you different from big cloud models",
    "do you remember things between chats", "do you have feelings or emotions",
    "are you a real person", "can you feel happy or sad", "tell me a little about yourself",
    "why were you built", "what are your main strengths", "what are your limitations",
    "can you check live weather or news", "do you know todays live score",
    "what time is it right now", "do you have a body", "are you a chatbot",
]

PLAYFUL_ADVICE_BASE = [
    "choose a random fruit", "name any vegetable quickly", "pick a number from one to ten",
    "suggest something fun to do tonight", "give me an indoor activity idea",
    "recommend a cozy drink for reading", "dogs or cats which vibe wins",
    "coffee or tea for a rainy afternoon", "pick a random board game night snack",
    "help me pick a weekend project", "something chill to watch after work",
    "give me a quick pep talk", "i feel stressed about an exam tomorrow",
    "how do i stop procrastinating tonight", "give me one simple focus tip",
    "should i take a short walk", "i had a rough day today",
    "pick a random mood for a playlist", "tell me a clean two line joke",
    "give me a silly tongue twister", "invent a fun nickname for my laptop",
    "suggest a creative writing warm up", "give me a quick riddle to solve",
    "pick a random dessert for friday", "what if i prefer spicy food",
    "what if i want something quieter", "what if i like dark colors instead",
    "nah give me a simpler option", "why did you pick that choice",
    "why not something more unusual", "can you make that sound funnier",
    "give me another casual idea", "make up a short bedtime story",
    "write a haiku about morning fog", "compose a limerick about coding",
]

FOLLOWUP_TEMPLATES = [
    "who built it?", "when was it launched?", "where did that happen?",
    "how long did it last?", "why was it important?", "what happened next?",
    "who directed it?", "who starred in it?", "how much did it cost?",
    "what came after that one?", "was there a sequel to it?", "who wrote the original?",
    "what year did it release?", "what other works came out around then?",
    "tell me about the rest of the series.", "what awards did it win?",
    "how was it received at the time?", "where is it located?",
    "what is it mainly used for?", "who replaced them later?",
    "did it win any championships?", "how did that conflict end?",
    "what caused it to stop?", "who founded the group?",
    "what else are they known for?", "explain that part more clearly.",
    "give me more details on the second one.", "no, i meant the earlier version.",
    "i was referring to the city, not the state.", "not the film, the novel.",
    "no, the older model instead.", "i meant its first album.",
    "what about its successor?", "and how big was it?", "how far is that from earth?",
    "does it still exist today?", "who currently owns it?",
    "when did it change names?", "what language was it written in?",
    "why did they cancel that project?",
    "tell me about the sequel", "explain the franchise", "what about the expedition",
    "describe the engine", "tell me more about the trilogy", "what happened to the crew",
    "how did the album perform", "who led the campaign", "when did the treaty end",
    "what else happened in that decade", "describe the original edition",
    "tell me about the spin-off", "explain the first season", "what about the second book",
    "how did that organization start", "tell me more about the spacecraft",
    "what was the main goal of the project", "who published the follow-up",
]

IDIOM_TEMPLATES = (
    "What does '{p}' mean?", "Explain the meaning of {p}.",
    "What is the idiom '{p}' about?", "Can you define the expression '{p}'?",
    "When do people say '{p}'?", "Meaning of {p}",
)

ENTITY_TEMPLATES = (
    "Tell me about {t}.", "What is {t}?", "When did {t} happen or come out?",
    "Give me a quick overview of {t}.", "Who made {t}?", "Explain {t} briefly.",
)
