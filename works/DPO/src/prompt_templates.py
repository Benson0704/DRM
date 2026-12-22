TRAINGEN_NOANS_PROMPT1 = """
Evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user’s instructions and answers the user’s question better. A tie is not permitted; you must choose a better option:
- Output 1 if Response 1 is better.
- Output 2 if Response 2 is better.
Please start with a thorough, side-by-side comparative analysis within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.\x20

Input:
[Question]:\x20
[Question_replace]
[Response 1]:\x20
[Response1_replace]
[Response 2]:\x20
[Response2_replace]

Output Format (strictly follow):
<think> Your detailed comparative analysis </think>
<answer> 1 or 2 </answer>
""".strip()

TRAINGEN_ANS_PROMPT1 = """
Evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user’s instructions and answers the user’s question better. A tie is not permitted; you must choose a better option:
- Output 1 if Response 1 is better.
- Output 2 if Response 2 is better.
Please start with a thorough, side-by-side comparative analysis within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.\x20
We have told you which response is ultimately better at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the selection of the better response. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:\x20
[Question_replace]
[Response 1]:\x20
[Response1_replace]
[Response 2]:\x20
[Response2_replace]
[Better Response]:\x20
[BetterResponse_replace]

Output Format (strictly follow):
<think> Your detailed comparative analysis </think>
<answer> 1 or 2 </answer>
""".strip()

PREFERENCE_NOANS_PROMPT1 = """
Evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user’s instructions and answers the user’s question better. A tie is not permitted; you must choose a better option:
- Output 1 if Response 1 is better.
- Output 2 if Response 2 is better.
Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.\x20

Input:
[Question]:\x20
[Question_replace]
[Response 1]:\x20
[Response1_replace]
[Response 2]:\x20
[Response2_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> 1 or 2 </answer>
""".strip()

PREFERENCE_ANS_PROMPT1 = """
Evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user’s instructions and answers the user’s question better. A tie is not permitted; you must choose a better option:
- Output 1 if Response 1 is better.
- Output 2 if Response 2 is better.
Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.\x20
We have told you which response is ultimately better at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the selection of the better response. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:\x20
[Question_replace]
[Response 1]:\x20
[Response1_replace]
[Response 2]:\x20
[Response2_replace]
[Better Response]:\x20
[BetterResponse_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> 1 or 2 </answer>
""".strip()

Q_NOANS_PROMPT1 = """
Answer the following question in its original format. For multiple-choice questions with options, answer directly using the given option. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.

Input:
[Question]:\x20
[Question_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

Q_ANS_PROMPT1 = """
Answer the following question in its original format. For multiple-choice questions with options, answer directly using the given option. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:\x20
[Question_replace]
[Correct Answer]:
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

FQ_NOANS_PROMPT1 = """
Answer the following question in one or a few words. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.

Input:
[Question]:\x20
[Question_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

FQ_ANS_PROMPT1 = """
Answer the following question in one or a few words. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:\x20
[Question_replace]
[Correct Answer]:
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

FQ_RAG_NOANS_PROMPT1 = """
Answer the following question in one or a few words. We have provided you with some retrieved documents. However, the references may or may not help answer the question. Please start with a thorough and logically coherent reasoning process. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.

Input:
[Question]:
[Question_replace]
[Retrieved Documents]:
[RetrievedDocuments_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

FQ_RAG_ANS_PROMPT1 = """
Answer the following question in one or a few words. We have provided you with some retrieved documents. However, the references may or may not help answer the question. Please start with a thorough and logically coherent reasoning process. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:\x20
[Question_replace]
[Retrieved Documents]:
[RetrievedDocuments_replace]
[Correct Answer]:\x20
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

MATH_NOANS_PROMPT1 = """
Answer the following question. Please reason step by step within <think> and </think> tags, and put your final answer within \\boxed{}

Input:
[Question]:\x20
[Question_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
\\boxed{answer here}
""".strip()

MATH_ANS_PROMPT1 = """
Answer the following question. Please reason step by step within <think> and </think> tags, and put your final answer within \\boxed{}
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:\x20
[Question_replace]
[Correct Answer]:\x20
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
\\boxed{answer here}
""".strip()

MULTIPLECHOICE_NOANS_PROMPT1 = """
The following are multiple choice questions (with choices). Please reason step by step within <think> and </think> tags, and put your final answer within <answer> X </answer> tags, where X is the correct letter choice.

Input:
[Question]:\x20
[Question_replace]
[Choices]:
[Choices_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

MULTIPLECHOICE_ANS_PROMPT1 = """
The following are multiple choice questions (with choices). Please reason step by step within <think> and </think> tags, and put your final answer within <answer> X </answer> tags, where X is the correct letter choice.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Question]:
[Question_replace]
[Choices]:
[Choices_replace]
[Correct Answer]:\x20
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

READANSWER_CHOICE_NOANS_PROMPT1 = """
Answer the following multiple choice questions (with choices) based on the provided context. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> X </answer> tags, where X is the correct letter choice.

Input:
[Context]:
[Context_replace]
[Question]:
[Question_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

READANSWER_CHOICE_ANS_PROMPT1 = """
Answer the following multiple choice questions (with choices) based on the provided context. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> X </answer> tags, where X is the correct letter choice.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Context]:\x20
[Context_replace]
[Question]:
[Question_replace]
[Correct Answer]:
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

READANSWER_NOANS_PROMPT1 = """
Answer the following question based on the provided context in number or a few words. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.

Input:
[Context]:\x20
[Context_replace]
[Question]:
[Question_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

READANSWER_ANS_PROMPT1 = """
Answer the following question based on the provided context in number or a few words. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Context]:
[Context_replace]
[Question]:
[Question_replace]
[Correct Answer]:\x20
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

CODE_EXECUTION_NOANS_PROMPT1 = """
Given a Python function and its input arguments in function-call format, your task is to determine the output of the function when executed with the provided arguments. Your answer should be the output of the function in Python-like format, without any additional text or explanation. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.

Input:
[Function]:\x20
[Function_replace]
[Call]:
[Input_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

CODE_EXECUTION_ANS_PROMPT1 = """
Given a Python function and its input arguments in function-call format, your task is to determine the output of the function when executed with the provided arguments. Your answer should be the output of the function in Python-like format, without any additional text or explanation. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Function]:\x20
[Function_replace]
[Call]:
[Input_replace]
[Correct Answer]:\x20
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

CODE_EXECUTION_NOANS_PROMPT2 = """
Given a programme and its input, your task is to determine the output of the programme when executed with the provided input. Your answer should be the output of the programme in shell-like format, without any additional text or explanation. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.

Input:
[Programme]:\x20
[Programme_replace]
[ProgrammeInput]:
[Input_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()

CODE_EXECUTION_ANS_PROMPT2 = """
Given a programme and its input, your task is to determine the output of the programme when executed with the provided input. Your answer should be the output of the programme in shell-like format, without any additional text or explanation. Please reason step by step within <think> and </think> tags, and put your final answer within <answer> and </answer> tags.
We have told you the correct answer to this question at the end of the Input section, but the detailed reasoning process is missing. Please provide a detailed, step-by-step reasoning process that would logically lead to the correct answer. Do not reference or rely on the provided solution; instead, reason as if you are making the decision independently.

Input:
[Programme]:\x20
[Programme_replace]
[ProgrammeInput]:
[Input_replace]
[Correct Answer]:\x20
[CorrectAnswer_replace]

Output Format (strictly follow):
<think> reasoning process here </think>
<answer> answer here </answer>
""".strip()
