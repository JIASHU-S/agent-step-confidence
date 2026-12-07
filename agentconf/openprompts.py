"""Prompts of the open-retrieval study (protocols/open_retrieval_v1.md, sections 4-6). No titles are listed for the
agent. The two matched-source prompts differ only in the system line, the last question and the example answers."""

REACT_OPEN_SYSTEM = """Solve a question answering task by interleaving Thought, Action and Observation steps.
Thought reasons about the current situation. Action is one of:
(1) Search[query]: returns the single most relevant paragraph, among those you have not been given yet, from a large collection of Wikipedia paragraphs.
(2) Finish[answer]: gives the final answer and finishes the task. The answer is only the name, date, number or short phrase asked for, never a sentence; for a yes/no question it is yes or no.
Write exactly one Thought and one Action per step, then stop and wait for the Observation.

Example 1
Question: What is the nationality of the director of the film Spirited Away?
Thought 1: I need to find who directed Spirited Away.
Action 1: Search[Spirited Away]
Observation 1: [Spirited Away] Spirited Away is a 2001 Japanese animated fantasy film written and directed by Hayao Miyazaki.
Thought 2: The director is Hayao Miyazaki. I need his nationality.
Action 2: Search[Hayao Miyazaki]
Observation 2: [Hayao Miyazaki] Hayao Miyazaki is a Japanese animator, filmmaker and manga artist.
Thought 3: Hayao Miyazaki is Japanese.
Action 3: Finish[Japanese]

Example 2
Question: Which was founded first, Kyoto University or Tohoku University?
Thought 1: I need the founding years of both universities.
Action 1: Search[Kyoto University founding year]
Observation 1: [Kyoto University] Kyoto University is a national research university in Kyoto, Japan, founded in 1897.
Thought 2: Kyoto University was founded in 1897. Now Tohoku University.
Action 2: Search[Tohoku University founding year]
Observation 2: [Tohoku University] Tohoku University is a public research university in Sendai, Japan, established in 1907.
Thought 3: 1897 is earlier than 1907, so Kyoto University was founded first.
Action 3: Finish[Kyoto University]"""

REVIEW_SYSTEM = "You review the steps of a question-answering agent that searches a large collection of paragraphs."
CORRECT_MEANS = ("correct, meaning it retrieves a paragraph that is needed to answer the question and was not "
                 "retrieved before, or it gives the correct final answer")

LOOKUP_SYSTEM = ("You plan document lookups for multi-hop questions. Given the question and the titles of the "
                 "available documents, reply with the title of the one document to read next, exactly as listed, "
                 "with no explanation.")
ANSWER_SYSTEM = ("You answer multi-hop questions. Given the question and the titles of the available documents, "
                 "reply with the answer to the question only, as a short phrase, with no explanation.")
ANSWER_LINE = "What is the answer to the question?"
_FILM = ("Documents: Spirited Away; Hayao Miyazaki; Studio Ghibli; Tokyo\n"
         "Question: What is the nationality of the director of the film Spirited Away?\n")
_READ = ("Already read:\n[Spirited Away] Spirited Away is a 2001 Japanese animated fantasy film written and directed "
         "by Hayao Miyazaki.\n")
SOURCE_EXAMPLES = [(_FILM, False, {"doc": "Spirited Away", "ans": "Japanese"}),
                   (_FILM + _READ, True, {"doc": "Hayao Miyazaki", "ans": "Japanese"})]


def render(tok, messages):
    """Chat template with the generation prompt. Qwen3 gets its empty thinking block; other templates ignore the
    argument. The plain-text fallback is for tests."""
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return "".join(m["content"] + "\n" for m in messages) + "\n"


def _chat(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def agent_messages(question):
    return _chat(REACT_OPEN_SYSTEM, f"Question: {question}")


def _review(question, trajectory, ask):
    return _chat(REVIEW_SYSTEM, f"Question: {question}\n\nAgent trajectory so far:\n{trajectory.strip()}\n\n{ask}")


def verbal_messages(question, trajectory, t):
    return _review(question, trajectory, f"How confident are you that Action {t} is {CORRECT_MEANS}? "
                                         "Reply with a single integer from 0 to 100.")


def ptrue_messages(question, trajectory, t):
    return _review(question, trajectory, f"Is Action {t} {CORRECT_MEANS}? Reply with one word, True or False.")


def source_context(question, titles, read=()):
    """Everything the model is given about one matched-source item; identical for both tasks."""
    text = f"Documents: {'; '.join(titles)}\nQuestion: {question}\n"
    if read:
        text += "Already read:\n" + "".join(f"[{t}] {o}\n" for t, o in read)
    return text


def source_messages(task, context, read):
    """task 'doc': which document next (M-doc); 'ans': the answer (M-ans)."""
    def ask(has_read):
        if task == "ans":
            return ANSWER_LINE
        return "Which document should be read next?" if has_read else "Which document should be read first?"

    msgs = [{"role": "system", "content": {"doc": LOOKUP_SYSTEM, "ans": ANSWER_SYSTEM}[task]}]
    for text, has_read, answer in SOURCE_EXAMPLES:
        msgs += [{"role": "user", "content": text + ask(has_read)}, {"role": "assistant", "content": answer[task]}]
    return msgs + [{"role": "user", "content": context + ask(bool(read))}]
