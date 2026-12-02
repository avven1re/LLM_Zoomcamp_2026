# Homework rag_helper




INSTRUCTIONS = '''
Your task is to answer questions from the course participants based on the provided context.

Use the context to find relevant information and provide accurate answers.
If the answer is not found in the context, respond with "I don't know"
'''

# Be aware: not using f-string f''' ... ''', because we will use .format() later
USER_PROMPT_TEMPLATE = '''
Question:
{question}

Context:
{context}
'''

class RAGBase:
    def __init__(
        self,
        index,
        llm_client,
        instructions = INSTRUCTIONS,
        prompt_template=USER_PROMPT_TEMPLATE,
        model = 'gpt-5.4-mini',
        ):
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model
        self.input_tokens = 0
        self.output_tokens = 0
        self.op_counts = 0
    
    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens

    def search(self, query, num_results=5):
        boost_dict = {'content': 2.0, 'filename': 1.5}
        
        return self.index.search(
            query,
            num_results = num_results,
            boost_dict = boost_dict,
        )

    def build_context(self, search_results):
        lines = []
        for doc in search_results:
            lines.append('Source' + doc['filename'])
            lines.append('Content: ' + doc['content'])
            lines.append('')
        return '\n'.join(lines).strip()

    def build_prompt(self, question, search_results):
        context = self.build_context(search_results)
        prompt = self.prompt_template.format(
            question=question,
            context=context
        )
        return prompt
    
    def llm(self, prompt):
        input_messages = [
            {'role': 'developer', 'content': self.instructions}, # constant
            {'role': 'user', 'content': prompt}             # varies
        ]
        
        response = self.llm_client.responses.create(
            model = self.model,
            input = input_messages,
        )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        self.op_counts += 1
        return response.output_text
    
    def rag(self, query):
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        answer = self.llm(prompt)
        return answer

    def summary(self):
        print(f'Total input tokens: {self.input_tokens}')
        print(f'Total output tokens: {self.output_tokens}')
        print('-'*10)
        print(f'Total token usage: {self.total_tokens}')
        print(f'Total running counts: {self.op_counts}')
        
    def reset_usage(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.op_counts = 0