import time
from src.api.llm_batched.inference import llm_chat
import random
from transformers import AutoTokenizer
from vllm import LLM
import json

DOC_ANALYSIS_TEMPLATE = '''Please analyze this document for its topic and categories:
{document}

Provide a comprehensive analysis that includes:
1. The broad category (coarse-grained) this document belongs to
2. The specific category (fine-grained) within that broad category
3. A concise, title-like description of the document's topic
Deliver the analysis in one concise paragraph.'''

PARSE_ANALYSIS_TEMPLATE = '''Given the following document analysis, parse it into a structured format with these fields:
- coarse_grained_category: The broader category of the document
- fine_grained_category: The more specific category
- topic: A concise, title-like description with key terms at the beginning, Original Sentence from the analysis text are suggested, but you can modify it to be more accurate and concise.

Analysis text: {analysis_text}

Provide the result in valid JSON format with exactly these fields. The output should be directly parsable as with json.loads()'''

# New templates for each specific feature
KEYWORDS_TEMPLATE = '''Extract a comprehensive list of at least 20 diverse keywords and concepts from this document:
{document}

Generate as many diverse, relevant keywords and concepts as possible. Include both specific terms and broader conceptual themes.'''

PARSE_KEYWORDS_TEMPLATE = '''Parse the following analysis into an array of distinct keywords and concepts:

Analysis: {analysis_text}

For the extract_keywords_batched function, I need:
- A list of diverse keywords and key concepts from the document
- Include both specific terms and broader conceptual themes
- Aim for at least 15-30 different keywords or more if found in text
- Keep each keyword or concept concise (1-3 words typically)

Return ONLY a valid JSON array of strings like this:
["keyword1", "keyword2", "concept1", "concept2", ...]

Do not include any explanations, just the JSON array.'''

QUERIES_TEMPLATE = '''Generate 20 diverse search queries that users might enter to find this document:
{document}

Create different types of queries that cover various aspects of the document content. Queries should be diverse in wording, length, and specificity.'''

PARSE_QUERIES_TEMPLATE = '''Parse the following list of search queries into a structured format:

Queries: {analysis_text}

For the extract_queries_batched function, I need:
- Exactly 20 diverse search queries users might enter to find this document
- Vary in length, specificity, and wording style
- Some queries should be questions, others should be keyword phrases
- Include both specific and general queries related to the document

Return ONLY a valid JSON array of strings like this:
["query1", "query2", "query3", ..., "query20"]

The array must contain exactly 10 queries. Do not include any explanations, just the JSON array.'''

SECTIONS_TEMPLATE = '''Identify 3-8 logical sections that would effectively organize this document's content:
{document}

Generate appropriate subtitle-style headings for each section that would help structure the document. Sections should be comprehensive and cover the full scope of the content.'''

PARSE_SECTIONS_TEMPLATE = '''Parse the following section suggestions into a structured format:

Sections: {analysis_text}

For the extract_sections_batched function, I need:
- Between 3-8 subtitle-style section headings that would organize this document
- Each heading should be specific and descriptive, avoid general headings like "Introduction" or "Conclusion"
- Cover the complete scope of topics in the document

Return ONLY a valid JSON array of strings like this:
["Section Heading 1", "Section Heading 2", "Section Heading 3", ...]

The array must contain between 3-8 section headings. Do not include any explanations, just the JSON array.'''

def extract_category_and_topic_batched(docs: list[str], llm, tokenizer, max_retries: int = 5) -> list[dict]:
    """
    Generate structured analysis for multiple documents in a single batch.
    
    Args:
        docs: List of document strings to analyze
        llm: Pre-loaded LLM instance
        tokenizer: Pre-loaded tokenizer instance
        max_retries: Maximum number of retry attempts for failed analyses
        
    Returns:
        List of dictionaries containing structured analysis results
    """
    if not docs:
        return []
    
    # Initialize results dictionary with None values
    results_dict = {doc: None for doc in docs}
    remaining_docs = docs.copy()
    retry_count = 0
    
    while remaining_docs and retry_count < max_retries:
        # First pass: Get natural language analysis
        analysis_prompts = [DOC_ANALYSIS_TEMPLATE.format(document=doc) for doc in remaining_docs]
        analysis_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=analysis_prompts, 
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.7 - retry_count * 0.1,  # Gradually reduce temperature on retries
            top_p=0.8,
        )
        
        # Second pass: Parse analyses into structured format
        parsing_prompts = [PARSE_ANALYSIS_TEMPLATE.format(analysis_text=response.strip()) 
                          for response in analysis_responses]
        
        parsed_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=parsing_prompts,
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.1,  # Lower temperature for more consistent JSON formatting
            top_p=0.9,
        )
        
        # Remove markdown formatting if present
        parsed_responses = [response.strip().replace("```json", "").replace("```", "") for response in parsed_responses]
        
        # Process responses and update remaining docs
        new_remaining_docs = []
        for doc, response, raw_analysis in zip(remaining_docs, parsed_responses, analysis_responses):
            try:
                result_dict = json.loads(response.strip())
                # Validate required fields
                required_fields = ["coarse_grained_category", "fine_grained_category", "topic"]
                if all(field in result_dict for field in required_fields):
                    result_dict["raw_response"] = raw_analysis.strip()  # Add raw analysis text
                    results_dict[doc] = result_dict
                else:
                    new_remaining_docs.append(doc)
            except json.JSONDecodeError:
                new_remaining_docs.append(doc)
        
        remaining_docs = new_remaining_docs
        retry_count += 1
        
        if remaining_docs:
            print(f"Retry {retry_count}: {len(remaining_docs)} documents remaining")
    
    # Convert results dictionary back to list in original order
    results = []
    for doc in docs:
        result = results_dict[doc]
        if result is None:
            print(f"Warning: Failed to analyze document after {max_retries} retries. First 100 chars: {doc[:100]}...")
            results.append({
                "coarse_grained_category": "analysis_failed",
                "fine_grained_category": "exceeded_max_retries",
                "topic": f"Failed to analyze after {max_retries} attempts",
                "raw_response": ""  # Empty string for failed analyses
            })
        else:
            results.append(result)
    
    return results

def extract_keywords_batched(docs: list[str], llm, tokenizer, max_retries: int = 5) -> list[list[str]]:
    """
    Extract keywords and concepts for multiple documents in a single batch.
    
    Args:
        docs: List of document strings to analyze
        llm: Pre-loaded LLM instance
        tokenizer: Pre-loaded tokenizer instance
        max_retries: Maximum number of retry attempts for failed analyses
        
    Returns:
        List of lists containing keywords for each document
    """
    if not docs:
        return []
    
    # Initialize results dictionary with None values
    results_dict = {doc: None for doc in docs}
    remaining_docs = docs.copy()
    retry_count = 0
    
    while remaining_docs and retry_count < max_retries:
        # First pass: Get natural language analysis
        analysis_prompts = [KEYWORDS_TEMPLATE.format(document=doc) for doc in remaining_docs]
        analysis_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=analysis_prompts, 
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.7 - retry_count * 0.1,  # Gradually reduce temperature on retries
            top_p=0.8,
        )
        
        # Second pass: Parse analyses into structured format
        parsing_prompts = [PARSE_KEYWORDS_TEMPLATE.format(analysis_text=response.strip()) 
                          for response in analysis_responses]
        
        parsed_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=parsing_prompts,
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.1,  # Lower temperature for more consistent JSON formatting
            top_p=0.9,
        )
        
        # Remove markdown formatting if present
        parsed_responses = [response.strip().replace("```json", "").replace("```", "") for response in parsed_responses]
        
        # Process responses and update remaining docs
        new_remaining_docs = []
        for doc, response in zip(remaining_docs, parsed_responses):
            try:
                result_list = json.loads(response.strip())
                if isinstance(result_list, list) and len(result_list) > 0:
                    results_dict[doc] = result_list
                else:
                    new_remaining_docs.append(doc)
            except json.JSONDecodeError:
                new_remaining_docs.append(doc)
        
        remaining_docs = new_remaining_docs
        retry_count += 1
        
        if remaining_docs:
            print(f"Retry {retry_count}: {len(remaining_docs)} documents remaining")
    
    # Convert results dictionary back to list in original order
    results = []
    for doc in docs:
        result = results_dict[doc]
        if result is None:
            print(f"Warning: Failed to extract keywords after {max_retries} retries. First 100 chars: {doc[:100]}...")
            results.append(["analysis_failed"])
        else:
            results.append(result)
    
    return results

def extract_queries_batched(docs: list[str], llm, tokenizer, max_retries: int = 5) -> list[list[str]]:
    """
    Extract potential user queries for multiple documents in a single batch.
    
    Args:
        docs: List of document strings to analyze
        llm: Pre-loaded LLM instance
        tokenizer: Pre-loaded tokenizer instance
        max_retries: Maximum number of retry attempts for failed analyses
        
    Returns:
        List of lists containing user queries for each document
    """
    if not docs:
        return []
    
    # Initialize results dictionary with None values
    results_dict = {doc: None for doc in docs}
    remaining_docs = docs.copy()
    retry_count = 0
    
    while remaining_docs and retry_count < max_retries:
        # First pass: Get natural language analysis
        analysis_prompts = [QUERIES_TEMPLATE.format(document=doc) for doc in remaining_docs]
        analysis_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=analysis_prompts, 
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.7 - retry_count * 0.1,  # Gradually reduce temperature on retries
            top_p=0.8,
        )
        
        # Second pass: Parse analyses into structured format
        parsing_prompts = [PARSE_QUERIES_TEMPLATE.format(analysis_text=response.strip()) 
                          for response in analysis_responses]
        
        parsed_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=parsing_prompts,
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.1,  # Lower temperature for more consistent JSON formatting
            top_p=0.9,
        )
        
        # Remove markdown formatting if present
        parsed_responses = [response.strip().replace("```json", "").replace("```", "") for response in parsed_responses]
        
        # Process responses and update remaining docs
        new_remaining_docs = []
        for doc, response in zip(remaining_docs, parsed_responses):
            try:
                result_list = json.loads(response.strip())
                if isinstance(result_list, list) and len(result_list) > 0:
                    results_dict[doc] = result_list
                else:
                    new_remaining_docs.append(doc)
            except json.JSONDecodeError:
                new_remaining_docs.append(doc)
        
        remaining_docs = new_remaining_docs
        retry_count += 1
        
        if remaining_docs:
            print(f"Retry {retry_count}: {len(remaining_docs)} documents remaining")
    
    # Convert results dictionary back to list in original order
    results = []
    for doc in docs:
        result = results_dict[doc]
        if result is None:
            print(f"Warning: Failed to extract queries after {max_retries} retries. First 100 chars: {doc[:100]}...")
            results.append(["analysis_failed"])
        else:
            results.append(result)
    
    return results

def extract_sections_batched(docs: list[str], llm, tokenizer, max_retries: int = 5) -> list[list[str]]:
    """
    Extract potential section subtitles for multiple documents in a single batch.
    
    Args:
        docs: List of document strings to analyze
        llm: Pre-loaded LLM instance
        tokenizer: Pre-loaded tokenizer instance
        max_retries: Maximum number of retry attempts for failed analyses
        
    Returns:
        List of lists containing section subtitles for each document
    """
    if not docs:
        return []
    
    # Initialize results dictionary with None values
    results_dict = {doc: None for doc in docs}
    remaining_docs = docs.copy()
    retry_count = 0
    
    while remaining_docs and retry_count < max_retries:
        # First pass: Get natural language analysis
        analysis_prompts = [SECTIONS_TEMPLATE.format(document=doc) for doc in remaining_docs]
        analysis_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=analysis_prompts, 
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.7 - retry_count * 0.1,  # Gradually reduce temperature on retries
            top_p=0.8,
        )
        
        # Second pass: Parse analyses into structured format
        parsing_prompts = [PARSE_SECTIONS_TEMPLATE.format(analysis_text=response.strip()) 
                          for response in analysis_responses]
        
        parsed_responses = llm_chat(
            llm=llm,
            tokenizer=tokenizer,
            inputs=parsing_prompts,
            offline=True,
            seed=random.randint(1, 10000),
            temperature=0.1,  # Lower temperature for more consistent JSON formatting
            top_p=0.9,
        )
        
        # Remove markdown formatting if present
        parsed_responses = [response.strip().replace("```json", "").replace("```", "") for response in parsed_responses]
        
        # Process responses and update remaining docs
        new_remaining_docs = []
        for doc, response in zip(remaining_docs, parsed_responses):
            try:
                result_list = json.loads(response.strip())
                if isinstance(result_list, list) and len(result_list) >= 3 and len(result_list) <= 8:
                    results_dict[doc] = result_list
                else:
                    new_remaining_docs.append(doc)
            except json.JSONDecodeError:
                new_remaining_docs.append(doc)
        
        remaining_docs = new_remaining_docs
        retry_count += 1
        
        if remaining_docs:
            print(f"Retry {retry_count}: {len(remaining_docs)} documents remaining")
    
    # Convert results dictionary back to list in original order
    results = []
    for doc in docs:
        result = results_dict[doc]
        if result is None:
            print(f"Warning: Failed to extract sections after {max_retries} retries. First 100 chars: {doc[:100]}...")
            results.append(["Error"])
        else:
            results.append(result)
    
    return results

if __name__ == "__main__":
    # Test the implementation
    model_name = "Qwen/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm = LLM(model=model_name)
    
    doc_list = [
        "You're confusing a lot of things here. Company B LLC will have it's sales run under Company A LLC, and cease operating as a separate entity These two are contradicting each other. If B LLC ceases to exist - it is not going to have it's sales run under A LLC, since there will be no sales to run for a non-existent company. What happens is that you merge B LLC into A LLC, and then convert A LLC into S Corp. So you're cancelling the EIN for B LLC, you're cancelling the EIN for A LLC - because both entities cease to exist. You then create a EIN for A Corp, which is the converted A LLC, and you create a DBA where A Corp DBA B Shop. You then go to the bank and open the account for A Corp DBA B Shop with the EIN you just created for A Corp. Get a better accountant. Before you convert to S-Corp.",
        "For simplicity, let's start by just considering cash back. In general, cash back from credit cards for personal use is not taxable, but for business use it is taxable (sort of, I'll explain later). The reason is most personal purchases are made with after tax dollars; you typically aren't deducting the cost of what you purchased from your personal income, so if you purchase something that costs $100 and you receive $2 back from the CC company, effectively you have paid $98 for that item but that wouldn't affect your tax bill. However, since businesses typically deduct most expenses, that same $100 deduction would have only been a $98 deduction for business tax purposes, so in this case the $2 should be accounted for. Note, you should not consider that $2 as income though; that would artificially inflate your revenue. It should be treated as a negative expense, similar to how you would handle returning an item you purchased and receiving a CC refund. Now for your specific questions: Part 1: As a small business owner, I wish to attend an annual seminar to improve my business. I have enough credit card reward points to cover the airfare, hotel, and rental car. Will those expenses still be deductible at the value displayed on the receipt? Effectively no, these expenses are not deductible. If you deduct them they will be completely counter-acted by the \"\"refund\"\" you receive for the payments. Part 2: Does it matter if those points are accrued on my personal credit card, rather than a business credit card? This is where it gets hairy. Suppose your company policy is that employees make purchases with their own personal credit cards and submit receipts for reimbursement. In this case the employer can simply reimburse and would not know or care if the employee is racking up rewards/points/cashback. The trick is, as the employee, you must always purchase business related items normally so you have receipts to show, and if you receive cashback on the side there seems to be a \"\"don't ask, don't tell\"\" rule that the IRS is OK with. It works the same way with heavy business travelers and airline miles- the free vacations those users get as perks are not treated as taxable income. However, I would not go out of my way to abuse this \"\"loophole\"\". Typically, things like travel (airfare, hotel, car rental, meals) are expected. But I wouldn't go purchase 100 company laptops on your personal card and ask the company to reimburse you. The company should purchase those 100 laptops on a company card and effectively reduce the sale price by the cashback received. (Or more realistically, negotiate a better discount with your account rep and just cut them a check.) Part 3: Would there be any difference between credit card points and brand-loyalty points? If the rental car were paid for with points earned directly on the rental car company's loyalty system (not a CC), would that yield a different result? There is no difference. Perhaps the simplest way to think about this is you can only deduct an expense that you actually incur. In other words, the expense should show up on a bank or CC statement. This is why when you volunteer and work 10 hours for a charity, you can't call that a \"\"donation\"\" of any amount of money because there is no actual payment made that would show up on a bank statement. Instead you could have billed the charity for your 10 hours of work, and then turned around and donated that same amount back to them, but it ends up being a wash."
            ]
    start_time = time.time()
    
    analyses = extract_category_and_topic_batched(doc_list, llm, tokenizer)
    category_time = time.time()
    print(f"\nCategory Analysis Results (completed in {category_time - start_time:.2f} seconds):")
    for doc, analysis in zip(doc_list, analyses):
        print(f"Document (first 100 chars): {doc[:100]}...")
        print(f"Analysis: {analysis}\n") 
        
    # Uncomment to test the new feature extraction functions
    keywords = extract_keywords_batched(doc_list, llm, tokenizer)
    keywords_time = time.time()
    print(f"\nKeywords Extraction Results (completed in {keywords_time - category_time:.2f} seconds):")
    for doc, kw_list in zip(doc_list, keywords):
        print(f"Document (first 100 chars): {doc[:100]}...")
        print(f"Keywords: {kw_list}\n")
    
    queries = extract_queries_batched(doc_list, llm, tokenizer)
    queries_time = time.time()
    print(f"\nQueries Extraction Results (completed in {queries_time - keywords_time:.2f} seconds):")
    for doc, q_list in zip(doc_list, queries):
        print(f"Document (first 100 chars): {doc[:100]}...")
        print(f"Queries: {q_list}\n")
    
    sections = extract_sections_batched(doc_list, llm, tokenizer)  
    sections_time = time.time()
    print(f"\nSections Extraction Results (completed in {sections_time - queries_time:.2f} seconds):")
    for doc, sect_list in zip(doc_list, sections):
        print(f"Document (first 100 chars): {doc[:100]}...")
        print(f"Sections: {sect_list}\n") 
    
    total_time = sections_time - start_time
    print(f"\nTotal processing time: {total_time:.2f} seconds")