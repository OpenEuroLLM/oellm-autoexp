"""Seed topics, user styles and personas for teacher-written prompts (bridge, chat, safety). Written for this
project; nothing is copied from an evaluation set."""

TOPICS = [
    "everyday household advice", "cooking and recipes", "personal finance and budgeting", "travel planning",
    "health and nutrition basics (general information)", "physical exercise", "a science concept explained",
    "a history question", "geography and culture of a European country", "local traditions and holidays",
    "writing a formal email or letter", "improving a short text", "grammar or word usage in the user's language",
    "a math word problem with numbers", "a logic puzzle", "planning a small event", "career and job applications",
    "studying and exam preparation", "a programming concept explained", "debugging a short piece of code",
    "comparing two products or options", "environment and sustainability", "gardening", "pets and animal care",
    "a book or film recommendation", "music and arts", "sports rules", "consumer rights and contracts (general)",
    "renting or buying a home", "parenting", "time management", "learning a language", "public transport",
    "a short poem or story request", "explaining a news-style topic neutrally", "a recipe conversion with units",
    "statistics in everyday life", "energy saving at home", "basic electronics or DIY repair", "astronomy",
]

STYLES = [
    "short and casual, one sentence", "detailed with some context about the user's situation",
    "a direct question", "a request with a concrete task and constraints", "informal with a small typo",
    "polite and formal", "two related questions in one message",
]

PERSONAS = [
    "a retired teacher who writes long, polite messages", "a busy nurse on a night shift, terse",
    "a first-year computer science student", "a small bakery owner", "a high-school student preparing for exams",
    "a software engineer who wants precise answers", "a parent of two young children", "a freelance translator",
    "a farmer interested in new technology", "a PhD student in biology", "a hobby photographer",
    "an elderly person new to computers", "a project manager in a logistics company", "a novelist with writer's block",
    "a mechanic who likes concrete steps", "a journalist checking facts", "a music teacher", "a civil servant",
    "a startup founder", "a person learning to cook", "a pharmacist", "a data analyst", "an architect",
    "a sports coach", "a tourist planning a trip", "a lawyer who wants plain-language summaries",
]

CHAT_TASKS = {
    "advice": "asks for practical advice about a situation in their life or work",
    "writing": "wants help writing or improving a text (email, essay, story, post, cover letter)",
    "explanation": "wants a concept explained and then asks follow-up questions to understand it better",
    "coding": "asks for help with code (writing, debugging or understanding a short program)",
    "planning": "wants help planning something (a trip, a project, a schedule, a budget)",
    "brainstorm": "wants ideas (names, gifts, activities, arguments) and then narrows them down",
}
