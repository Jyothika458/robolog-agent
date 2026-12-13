"""RoboLog-Agent: LLM agents for natural-language analytics over multivariate robot sensor logs.

Main entry points
-----------------
- robolog.data.load_cmapss / robolog.data.simulate_robot_logs : datasets
- robolog.llm.make_llm                                         : LLM backends (Gemini, Groq, local HF, ...)
- robolog.rag.build_retriever                                  : RAG knowledge base
- robolog.agent.PandasAgent / robolog.agent.SQLAgent           : NL -> code -> answer agents
- robolog.anomaly                                              : detection + NL anomaly explanation
- robolog.eval                                                 : benchmark, metrics, DS-1000
"""

__version__ = "1.0.0"
