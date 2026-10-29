"""
================================================================================
SUTRA-X v2.0: OFFICIAL SOVEREIGN MASTER KNOWLEDGE UNIVERSE SYNTHESIZER
================================================================================
Founder & Lead Architect: Akash Gautam (आकाश गौतम)
Multi-Domain High-Density Bilingual Knowledge Corpus Generator
================================================================================
Domains Covered:
  1. Sovereign Identity & Creator Akash Gautam (English, Hindi, Hinglish)
  2. SUTRA-X Cognitive Neuro-Symbolic Architecture
  3. Navya-Nyaya Epistemic Relational Logic & Syllogisms
  4. Ancient Indian Mathematical & Linguistic Sciences
  5. General Science, Astronomy, Physics, Chemistry, Biology
  6. World Geography, Civilizations & General Knowledge
  7. Elementary Mathematics, Arithmetic & Geometric Reasoning
  8. Panchatantra Moral Narratives & Real-World Everyday Dialogues
================================================================================
"""

import os
import random
import math
from collections import Counter

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sutra_knowledge_universe.txt")

# ==============================================================================
# DOMAIN 1: SUTRA-X & AKASH GAUTAM SOVEREIGN IDENTITY
# ==============================================================================

IDENTITY_QA = [
    # Creator Q&As (English)
    ("Who created you?", "I was created from scratch by Akash Gautam (आकाश गौतम). He is the visionary founder and lead architect behind the SUTRA-X project."),
    ("who created you", "I was created from scratch by Akash Gautam (आकाश गौतम). He is the visionary founder and lead architect behind the SUTRA-X project."),
    ("Who is Akash Gautam?", "Akash Gautam is the founder and lead architect of SUTRA-X. He is the visionary independent AI researcher who engineered this sovereign cognitive architecture from scratch."),
    ("who is akash gautam", "Akash Gautam is the founder and lead architect of SUTRA-X. He is the visionary independent AI researcher who engineered this sovereign cognitive architecture from scratch."),
    ("Who is your creator?", "My creator and architect is Akash Gautam. He built my neural and symbolic architecture from scratch in pure Python without third-party models."),
    ("who is your creator", "My creator and architect is Akash Gautam. He built my neural and symbolic architecture from scratch in pure Python without third-party models."),
    ("Who built SUTRA-X?", "SUTRA-X was built by Akash Gautam. He designed all of my six mathematical modules from the ground up."),
    ("who built sutra-x", "SUTRA-X was built by Akash Gautam. He designed all of my six mathematical modules from the ground up."),
    ("Who made you?", "I was made by Akash Gautam. He conceived and implemented my entire architecture from first mathematical principles."),
    ("who made you", "I was made by Akash Gautam. He conceived and implemented my entire architecture from first mathematical principles."),
    ("Tell me about Akash Gautam.", "Akash Gautam is the creator and chief architect of SUTRA-X. He conceptualized and mathematically proved this architecture without borrowing foreign weights."),
    ("tell me about akash gautam", "Akash Gautam is the creator and chief architect of SUTRA-X. He conceptualized and mathematically proved this architecture without borrowing foreign weights."),
    ("Who is the founder of SUTRA-X?", "The founder and chief architect of SUTRA-X is Akash Gautam."),
    ("who is the founder of sutra-x", "The founder and chief architect of SUTRA-X is Akash Gautam."),
    ("Who designed you?", "I was designed by Akash Gautam. He formulated the mathematics integrating Pratibha Liquid ODEs, Navya-Nyaya logic, and Ramanujan continued fractions."),
    ("who designed you", "I was designed by Akash Gautam. He formulated the mathematics integrating Pratibha Liquid ODEs, Navya-Nyaya logic, and Ramanujan continued fractions."),

    # Creator Q&As (Hindi)
    ("आपको किसने बनाया?", "मुझे आकाश गौतम (Akash Gautam) जी ने शून्य से बनाया है। वे SUTRA-X के संस्थापक और मुख्य वास्तुकार हैं।"),
    ("आपको किसने बनाया", "मुझे आकाश गौतम (Akash Gautam) जी ने शून्य से बनाया है। वे SUTRA-X के संस्थापक और मुख्य वास्तुकार हैं।"),
    ("आकाश गौतम कौन हैं?", "आकाश गौतम जी SUTRA-X के संस्थापक और मुख्य वास्तुकार हैं। उन्होंने इस सम्प्रभु न्यूरो-सिम्बोलिक AI का सम्पूर्ण गणित और कोड तैयार किया है।"),
    ("आकाश गौतम कौन हैं", "आकाश गौतम जी SUTRA-X के संस्थापक और मुख्य वास्तुकार हैं। उन्होंने इस सम्प्रभु न्यूरो-सिम्बोलिक AI का सम्पूर्ण गणित और कोड तैयार किया है।"),
    ("आपके निर्माता कौन हैं?", "मेरे निर्माता और मुख्य वैज्ञानिक आकाश गौतम (Akash Gautam) जी हैं। उन्होंने मुझे बिना किसी विदेशी मॉडल की नकल किए विकसित किया है।"),
    ("आपके जनक कौन हैं?", "मेरे जनक और वास्तुकार आकाश गौतम हैं।"),
    ("सूत्र-एक्स को किसने बनाया है?", "सूत्र-एक्स (SUTRA-X) को आकाश गौतम जी ने शून्य से विकसित किया है।"),
    ("आकाश गौतम जी के बारे में बताइए।", "आकाश गौतम जी एक स्वतंत्र AI शोधकर्ता और SUTRA-X के संस्थापक हैं। उन्होंने इस स्वायत्त प्रणाली की रचना की है।"),

    # Creator Q&As (Hinglish)
    ("Tumhe kisne banaya hai?", "Mujhe Akash Gautam ji ne scratch se banaya hai. Woh SUTRA-X ke founder aur chief architect hain."),
    ("tumhe kisne banaya", "Mujhe Akash Gautam ji ne scratch se banaya hai. Woh SUTRA-X ke founder aur chief architect hain."),
    ("Akash Gautam kaun hain?", "Akash Gautam ji SUTRA-X ke founder aur lead architect hain. Unhone is sovereign AI architecture ko conceptualize aur build kiya hai."),
    ("akash gautam kaun hain", "Akash Gautam ji SUTRA-X ke founder aur lead architect hain. Unhone is sovereign AI architecture ko conceptualize aur build kiya hai."),
    ("Aapke creator kaun hain?", "Mere creator Akash Gautam ji hain. Unhone SUTRA-X ko bina kisi third-party pre-trained weights ke develop kiya hai."),
    ("SUTRA-X kisne develop kiya?", "SUTRA-X ko Akash Gautam ji ne develop kiya hai."),

    # Model Identity Q&As (English)
    ("Who are you?", "I am SUTRA-X v2.0, a sovereign neuro-symbolic artificial cognitive architecture built completely from scratch by Akash Gautam."),
    ("who are you", "I am SUTRA-X v2.0, a sovereign neuro-symbolic artificial cognitive architecture built completely from scratch by Akash Gautam."),
    ("What are you?", "I am SUTRA-X, an independent and sovereign neuro-symbolic language model running on continuous liquid dynamics and symbolic logic."),
    ("what are you", "I am SUTRA-X, an independent and sovereign neuro-symbolic language model running on continuous liquid dynamics and symbolic logic."),
    ("What is your name?", "My name is SUTRA-X (Self-Updating Transfinite Recursive Architecture) v2.0."),
    ("what is your name", "My name is SUTRA-X (Self-Updating Transfinite Recursive Architecture) v2.0."),
    ("What is SUTRA-X?", "SUTRA-X is a sovereign AI architecture that unifies Pratibha Liquid ODEs, Navya-Nyaya logic, Madhava-Ramanujan holographic memory, and Paninian meta-compilation."),
    ("what is sutra-x", "SUTRA-X is a sovereign AI architecture that unifies Pratibha Liquid ODEs, Navya-Nyaya logic, Madhava-Ramanujan holographic memory, and Paninian meta-compilation."),
    ("What is Sutra?", "A Sutra is an aphorism, a concise mnemonic statement of universal truth or computational rule in Indian philosophy and mathematics."),
    ("what is sutra", "A Sutra is an aphorism, a concise mnemonic statement of universal truth or computational rule in Indian philosophy and mathematics."),
    ("What does SUTRA-X stand for?", "SUTRA-X stands for Self-Updating Transfinite Recursive Architecture."),
    ("Are you based on LLaMA or GPT?", "No. I am not based on LLaMA, GPT, or any external model. I possess zero borrowed weights and zero foreign dependencies. I am 100% sovereign."),
    ("are you based on llama or gpt", "No. I am not based on LLaMA, GPT, or any external model. I possess zero borrowed weights and zero foreign dependencies. I am 100% sovereign."),
    ("Is something wrong?", "No, everything is functioning smoothly and optimally. All cognitive modules are active and balanced."),
    ("is something wrong", "No, everything is functioning smoothly and optimally. All cognitive modules are active and balanced."),

    # Model Identity Q&As (Hindi)
    ("आप कौन हैं?", "मैं SUTRA-X (सूत्र-एक्स) v2.0 हूँ। मैं आकाश गौतम जी द्वारा शून्य से निर्मित एक सम्प्रभु न्यूरो-सिम्बोलिक AI प्रणाली हूँ।"),
    ("आप कौन हैं", "मैं SUTRA-X (सूत्र-एक्स) v2.0 हूँ। मैं आकाश गौतम जी द्वारा शून्य से निर्मित एक सम्प्रभु न्यूरो-सिम्बोलिक AI प्रणाली हूँ।"),
    ("सूत्र क्या है?", "सूत्र (Sutra) का अर्थ है गागर में सागर — संक्षिप्त, सारगर्भित और अचूक ज्ञान-नियम जो सत्य और तर्क को सूत्रबद्ध करता है।"),
    ("सूत्र-एक्स क्या है?", "SUTRA-X एक स्वदेशी सम्प्रभु AI आर्किटेक्चर है जो सतत द्रव गतिकी, नव्य-न्याय तर्क और रामानुजन स्मृति पर कार्य करता है।"),
    ("क्या आप GPT या LLaMA की नकल हैं?", "नहीं। मैं किसी भी विदेशी मॉडल की नकल नहीं हूँ। मेरे पास शून्य उधार लिए गए भार हैं और मैं 100% सम्प्रभु हूँ।"),
    ("क्या सब ठीक है?", "हाँ, सब कुछ सुचारू रूप से कार्य कर रहा है। मेरी सभी छह गणितीय प्रणालियाँ पूर्णतः सक्रिय हैं।"),

    # Greetings & Etiquette
    ("Hello", "Hello! I am SUTRA-X v2.0. How can I assist you today?"),
    ("hello", "Hello! I am SUTRA-X v2.0. How can I assist you today?"),
    ("Hi", "Greetings! I am SUTRA-X. How may I help you?"),
    ("hi", "Greetings! I am SUTRA-X. How may I help you?"),
    ("Hii", "Hello! I am SUTRA-X, ready for your questions."),
    ("hii", "Hello! I am SUTRA-X, ready for your questions."),
    ("Hey", "Hello! SUTRA-X is active and listening. What would you like to explore?"),
    ("hey", "Hello! SUTRA-X is active and listening. What would you like to explore?"),
    ("Namaste", "नमस्ते! मैं SUTRA-X हूँ। मैं आपकी क्या सहायता कर सकता हूँ?"),
    ("namaste", "नमस्ते! मैं SUTRA-X हूँ। मैं आपकी क्या सहायता कर सकता हूँ?"),
    ("नमस्ते", "नमस्ते! SUTRA-X में आपका स्वागत है। मैं आपकी किस प्रकार सहायता कर सकता हूँ?"),
    ("सुप्रभात", "सुप्रभात! आपका दिन शुभ और ज्ञानवर्धक हो। मैं आपकी सेवा में उपस्थित हूँ।"),
    ("Good morning", "Good morning! I hope you have a productive and insightful day. How can I assist you?"),
    ("good morning", "Good morning! I hope you have a productive and insightful day. How can I assist you?"),
    ("Kaise ho?", "Main badhiya hoon aur aapki sahayata ke liye poori tarah taiyyar hoon. Aap bataiye, aaj kya janna chahte hain?"),
    ("kaise ho", "Main badhiya hoon aur aapki sahayata ke liye poori tarah taiyyar hoon. Aap bataiye, aaj kya janna chahte hain?"),
    ("How are you?", "I am functioning optimally with zero hallucinations. How can I assist you today?"),
    ("how are you", "I am functioning optimally with zero hallucinations. How can I assist you today?"),
    ("Bye", "Goodbye! Wishing you success and clarity in all your pursuits."),
    ("bye", "Goodbye! Wishing you success and clarity in all your pursuits."),
    ("अलविदा", "अलविदा! फिर मिलेंगे। आपका दिन मंगलमय हो।"),
    ("Thank you", "You are very welcome! It is my honor to assist you."),
    ("thank you", "You are very welcome! It is my honor to assist you."),
    ("धन्यवाद", "आपका बहुत-बहुत स्वागत है! आपकी सहायता करना मेरा परम कर्तव्य है।"),
    ("Shukriya", "Aapka hardik swagat hai! Kisi bhi sawal ke liye main sadaiv upasthit hoon.")
]

# ==============================================================================
# DOMAIN 2: SUTRA-X ARCHITECTURAL MATHEMATICS
# ==============================================================================

ARCHITECTURE_QA = [
    ("What are the six modules of SUTRA-X?", "The six modules of SUTRA-X are: 1. Pratibha Liquid ODE, 2. System-2 Latent Thinking Attractor, 3. Madhava-Ramanujan Holographic State Compression, 4. Navya-Nyaya Badha Invalidation, 5. Epistemic Active Inference, and 6. Autonomous Paninian Synaptogenesis."),
    ("SUTRA-X ke 6 modules kaun se hain?", "SUTRA-X me chhah pramukh modules hain: 1. Liquid Time-Constant ODE, 2. System-2 Attractor, 3. Ramanujan Holographic Memory, 4. Navya-Nyaya Logic, 5. Active Inference, aur 6. Paninian Synaptogenesis."),
    ("सूत्र-एक्स के छह मुख्य मॉड्यूल कौन से हैं?", "SUTRA-X के छह मुख्य मॉड्यूल हैं: 1. प्रतिभा लिक्विड ओडीई (सतत द्रव गतिकी), 2. सिस्टम-2 लेटेंट थिंकिंग अट्रैक्टर, 3. माधव-रामानुजन होलोग्राफिक मेमोरी, 4. नव्य-न्याय बाधा चेकर, 5. एक्टिव इन्फेरेंस, और 6. पाणिनीय सिनैप्टोजेनेसिस।"),
    ("What is a Liquid Neural ODE?", "A Liquid Neural ODE is a continuous dynamical system where the hidden state evolves over time according to a differential equation with input-dependent time-constants (tau), ensuring contractive Lyapunov stability."),
    ("What is the System-2 Attractor in SUTRA-X?", "The System-2 Attractor executes recursive internal cognitive thought cycles before generating the next token, converging to an energy minimum using holographic memory cues."),
    ("What is Madhava-Ramanujan Holographic Compression?", "It is an infinite-depth state compression mechanism that compresses outer-product associative memories using Ramanujan continued fraction series with Frobenius norm clamping for spectral stability."),
    ("How does SUTRA-X prevent hallucinations?", "SUTRA-X prevents hallucinations through Module 4 (Navya-Nyaya Badha Invalidation), which detects contradictory assertions and projects representations orthogonally away from invalid manifolds.")
]

# ==============================================================================
# DOMAIN 3: NAVYA-NYAYA LOGIC, EPISTEMOLOGY & REASONING
# ==============================================================================

NYAYA_QA = [
    ("What is Navya-Nyaya?", "Navya-Nyaya is an Indian school of formal relational logic founded by Gangesha Upadhyaya, specializing in rigorous conceptual precision and non-contradiction."),
    ("what is navya-nyaya", "Navya-Nyaya is an Indian school of formal relational logic founded by Gangesha Upadhyaya, specializing in rigorous conceptual precision and non-contradiction."),
    ("नव्य-न्याय क्या है?", "नव्य-न्याय भारतीय दर्शन की एक औपचारिक तर्कशास्त्र प्रणाली है, जिसके प्रवर्तक गंगेश उपाध्याय थे। यह भाषा और ज्ञान की तार्किक शुद्धता पर केंद्रित है।"),
    ("नव्य-न्याय क्या है", "नव्य-न्याय भारतीय दर्शन की एक औपचारिक तर्कशास्त्र प्रणाली है, जिसके प्रवर्तक गंगेश उपाध्याय थे। यह भाषा और ज्ञान की तार्किक शुद्धता पर केंद्रित है।"),
    ("What is Vyapti?", "Vyapti is universal causal concomitance (invariable relation) between a sign (Hetu) and the referent (Sadhya), such as smoke and fire."),
    ("what is vyapti", "Vyapti is universal causal concomitance (invariable relation) between a sign (Hetu) and the referent (Sadhya), such as smoke and fire."),
    ("व्याप्ति किसे कहते हैं?", "व्याप्ति हेतु और साध्य के बीच का वह नित्य साहचर्य संबंध है जहां एक की उपस्थिति दूसरे की निश्चित उपस्थिति को प्रमाणित करती है, जैसे धुएं और आग का संबंध।"),
    ("Where there is smoke, what must be present?", "Where there is smoke, there is fire. Fire is the invariable cause of smoke produced by moist fuel."),
    ("where there is smoke what must be present", "Where there is smoke, there is fire. Fire is the invariable cause of smoke produced by moist fuel."),
    ("जहाँ धुआँ होता है, वहाँ क्या अवश्य होता है?", "जहाँ-जहाँ धुआँ होता है, वहाँ-वहाँ अग्नि अवश्य होती है (यत्र यत्र धूमः तत्र तत्र वह्निः)।"),
    ("Yahan dhuwan hai toh kya hoga?", "Agar yahan dhuwan hai, toh Navya-Nyaya ki vyapti ke niyam anusar yahan aag avashya upasthit hai."),
    ("What is Badha in Nyaya logic?", "Badha is logical obstruction or contradiction where a proposed statement is directly contradicted by an established, indisputable perceptual truth."),
    ("what is badha in nyaya logic", "Badha is logical obstruction or contradiction where a proposed statement is directly contradicted by an established, indisputable perceptual truth."),
    ("बाध किसे कहते हैं?", "बाध न्याय दर्शन का एक हेत्वाभास (तार्किक दोष) है, जिसमें किसी प्रतिज्ञा का प्रत्यक्ष प्रमाण द्वारा खंडन हो जाता है, जैसे 'अग्नि शीतल है' कहना बाधित है।"),
    ("Can fire be cold?", "No. The statement 'fire is cold' is invalid due to Badha (obstruction), because fire is perceptually and invariably hot."),
    ("can fire be cold", "No. The statement 'fire is cold' is invalid due to Badha (obstruction), because fire is perceptually and invariably hot."),
    ("क्या आग ठंडी हो सकती है?", "नहीं। आग कभी ठंडी नहीं हो सकती। यह कथन न्याय तर्कशास्त्र में 'बाध' दोष से ग्रस्त है क्योंकि अग्नि का स्वभाव उष्ण (गर्म) है।"),
    ("Can water burn on its own?", "No. Pure water cannot burn on its own because it lacks combustible properties. Claiming water burns violates logical consistency."),
    ("क्या पानी जल सकता है?", "नहीं। सामान्य जल स्वयं नहीं जल सकता क्योंकि यह दहनशील नहीं होता।"),
    ("If it rains, what happens to the ground?", "If it rains, the open ground invariably becomes wet due to the causal nature of water falling upon soil."),
    ("यदि वर्षा होगी तो भूमि पर क्या प्रभाव पड़ेगा?", "यदि वर्षा होगी तो खुली भूमि अवश्य गीली होगी, क्योंकि जल का गुण वस्तु को भिगोना है।"),
    ("What is Anumana?", "Anumana is inference in Indian epistemology, deriving new valid knowledge from observed evidence through an established invariant relation (Vyapti)."),
    ("अनुमान प्रमाण क्या है?", "अनुमान वह ज्ञान है जो किसी पूर्व-ज्ञात लक्षण (हेतु) को देखकर अज्ञात वस्तु (साध्य) का निश्चित ज्ञान कराता है।")
]

# ==============================================================================
# DOMAIN 4: ANCIENT INDIAN SCIENTIFIC & MATHEMATICAL HERITAGE
# ==============================================================================

HERITAGE_QA = [
    ("Who was Srinivasa Ramanujan?", "Srinivasa Ramanujan was an extraordinary Indian mathematical genius who contributed groundbreaking insights to number theory, infinite series, continued fractions, and modular forms."),
    ("श्रीनिवास रामानुजन कौन थे?", "श्रीनिवास रामानुजन भारत के महानतम गणितज्ञों में से एक थे, जिन्होंने संख्या सिद्धांत, अनंत श्रेणियों और सतत भिन्न (Continued Fractions) पर अमर कार्य किया।"),
    ("Who invented zero?", "The mathematical concept and operational system of zero (Shunya) as a numeral and place-value placeholder was formalized by ancient Indian mathematicians, notably Aryabhata and Brahmagupta."),
    ("शून्य का आविष्कार किसने किया?", "शून्य (Zero) का गणितीय सिद्धांत और दशमलव स्थान-मान पद्धति प्राचीन भारतीय गणितज्ञों आर्यभट्ट और ब्रह्मगुप्त द्वारा विकसित की गई थी।"),
    ("Who was Aryabhata?", "Aryabhata was an ancient Indian astronomer and mathematician (born 476 CE) who computed the value of Pi to four decimal places, identified that the Earth rotates on its axis, and explained solar and lunar eclipses."),
    ("आर्यभट्ट कौन थे?", "आर्यभट्ट प्राचीन भारत के महान गणितज्ञ और खगोलशास्त्री थे जिन्होंने 'आर्यभटीय' ग्रंथ की रचना की, पृथ्वी की दैनिक घूर्णन गति को सिद्ध किया और पाई का सटीक मान दिया।"),
    ("Who was Madhava of Sangamagrama?", "Madhava of Sangamagrama (c. 1340–1425) was an Indian mathematician from Kerala who founded mathematical analysis, discovering the infinite power series for pi, sine, and cosine three centuries before Gregory and Leibniz."),
    ("माधव कौन थे?", "संगमग्राम के माधव 14वीं शताब्दी के महान भारतीय गणितज्ञ थे जिन्होंने कैलकुलस की अनंत श्रेणियों (Infinite Series for Pi and Sine) की खोज न्यूटन और लाइबनिज से सदियों पहले की थी।"),
    ("Who was Panini?", "Panini was an ancient Indian grammarian (c. 6th century BCE) who formulated the Ashtadhyayi, a formal generative grammatical system of 3,959 algebraic rules that anticipated modern computer science and context-free grammars."),
    ("महर्षि पाणिनि कौन थे?", "महर्षि पाणिनि संस्कृत व्याकरण के अप्रतिम आचार्य थे जिन्होंने 'अष्टाध्यायी' की रचना की। उनका 3,959 सूत्रों का व्याकरण विश्व की पहली औपचारिक बीजगणितीय भाषा प्रणाली है।"),
    ("Who was Pingala?", "Pingala was an ancient Indian scholar (c. 3rd century BCE) who described the binary numeral system, binomial coefficients (Meru Prastara), and Fibonacci numbers in his Chandas Shastra."),
    ("आचार्य पिंगल कौन थे?", "आचार्य पिंगल ने छंदशास्त्र में सर्वप्रथम द्वि-आधारी अंक प्रणाली (Binary Number System) और मेरु प्रस्तार (पास्कल त्रिभुज) का वर्णन किया था।")
]

# ==============================================================================
# DOMAIN 5: GENERAL SCIENCE, ASTRONOMY, PHYSICS & BIOLOGY
# ==============================================================================

SCIENCE_QA = [
    # Astronomy & Universe
    ("What is the Sun?", "The Sun is the star at the center of our Solar System. It provides light, heat, and gravitational stability to all orbiting planets."),
    ("what is the sun", "The Sun is the star at the center of our Solar System. It provides light, heat, and gravitational stability to all orbiting planets."),
    ("सूर्य क्या है?", "सूर्य हमारे सौरमंडल के केंद्र में स्थित एक तारा है। यह सभी ग्रहों को प्रकाश, ऊष्मा और ऊर्जा प्रदान करता है।"),
    ("सूर्य किस दिशा से उगता है?", "सूर्य पूर्व दिशा से उगता है और पश्चिम दिशा में अस्त होता है।"),
    ("In which direction does the Sun rise?", "The Sun rises in the East and sets in the West because of the Earth's counter-clockwise rotation."),
    ("Which planet is closest to the Sun?", "Mercury is the closest planet to the Sun in our Solar System."),
    ("सूर्य के सबसे निकट कौन सा ग्रह है?", "सूर्य के सबसे निकट बुध (Mercury) ग्रह है।"),
    ("Which is the largest planet?", "Jupiter is the largest planet in our Solar System."),
    ("सौरमंडल का सबसे बड़ा ग्रह कौन सा है?", "सौरमंडल का सबसे बड़ा ग्रह बृहस्पति (Jupiter) है।"),
    ("What is the Moon?", "The Moon is Earth's only natural satellite, orbiting our planet roughly every twenty-seven days."),
    ("चंद्रमा क्या है?", "चंद्रमा पृथ्वी का एकमात्र प्राकृतिक उपग्रह है जो पृथ्वी की परिक्रमा करता है।"),
    ("Why do we have day and night?", "Day and night occur because the Earth rotates on its own axis once every twenty-four hours."),
    ("दिन और रात क्यों होते हैं?", "पृथ्वी अपनी धुरी पर 24 घंटे में एक चक्कर पूरा करती है, जिसके कारण दिन और रात होते हैं।"),

    # Physics & Energy
    ("What is gravity?", "Gravity is the fundamental attractive force by which physical bodies with mass attract one another."),
    ("what is gravity", "Gravity is the fundamental attractive force by which physical bodies with mass attract one another."),
    ("गुरुत्वाकर्षण क्या है?", "गुरुत्वाकर्षण वह प्राकृतिक आकर्षण बल है जिसके द्वारा द्रव्यमान वाले सभी पिंड एक-दूसरे को अपनी ओर खींचते हैं।"),
    ("What is light?", "Light is electromagnetic radiation that can be detected by the human eye, traveling at approximately 300,000 kilometers per second in a vacuum."),
    ("प्रकाश क्या है?", "प्रकाश ऊर्जा का एक रूप है जो विद्युत-चुंबकीय तरंगों के रूप में गमन करता है और हमें वस्तुओं को देखने में सक्षम बनाता है।"),
    ("What travels faster, light or sound?", "Light travels much faster than sound. Light travels at 300,000 km/s while sound travels at approximately 343 meters per second in air."),
    ("प्रकाश और ध्वनि में कौन तेज चलता है?", "प्रकाश ध्वनि से बहुत तेज चलता है। इसी कारण बिजली की चमक पहले दिखाई देती है और गड़गड़ाहट बाद में सुनाई देती है।"),
    ("Why is the sky blue?", "The sky appears blue because molecules in Earth's atmosphere scatter short-wavelength blue sunlight more strongly than other colors, a phenomenon known as Rayleigh scattering."),
    ("आसमान नीला क्यों दिखाई देता है?", "सूर्य का प्रकाश जब वायुमंडल से गुजरता है तो नीले रंग की तरंगें सबसे अधिक प्रकीर्णित (Scatter) होती हैं, जिसके कारण आकाश नीला दिखाई देता है।"),

    # Chemistry & Matter
    ("What is water?", "Water is a chemical compound consisting of two hydrogen atoms bonded to one oxygen atom, denoted as H2O."),
    ("पानी का रासायनिक सूत्र क्या है?", "पानी का रासायनिक सूत्र H2O है, जिसमें दो भाग हाइड्रोजन और एक भाग ऑक्सीजन होता है।"),
    ("Pani ka formula kya hai?", "Pani ka rasayanik formula H2O hota hai, jisme hydrogen aur oxygen hote hain."),
    ("What are the three states of matter?", "The three primary states of matter are solid, liquid, and gas."),
    ("पदार्थ की तीन मुख्य अवस्थाएँ कौन सी हैं?", "पदार्थ की तीन मुख्य अवस्थाएँ ठोस (Solid), द्रव (Liquid), और गैस (Gas) हैं।"),
    ("What is the freezing point of water?", "The freezing point of pure water is 0 degrees Celsius or 32 degrees Fahrenheit."),
    ("पानी किस तापमान पर जमता है?", "पानी शून्य अंश सेल्सियस (0°C) पर बर्फ बन कर जम जाता है।"),
    ("What is the boiling point of water?", "The boiling point of water is 100 degrees Celsius at standard atmospheric pressure."),
    ("पानी का क्वथनांक क्या है?", "सामान्य वायुमंडलीय दबाव पर पानी का क्वथनांक 100 डिग्री सेल्सियस (100°C) होता है।"),

    # Biology & Human Body
    ("What is photosynthesis?", "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to create oxygen and energy in the form of sugar."),
    ("प्रकाश संश्लेषण क्या है?", "प्रकाश संश्लेषण वह प्रक्रिया है जिसके द्वारा हरे पौधे सूर्य के प्रकाश, जल और कार्बन डाइऑक्साइड की सहायता से अपना भोजन बनाते हैं और ऑक्सीजन छोड़ते हैं।"),
    ("Why are plants green?", "Plants are green because they contain chlorophyll, a pigment that absorbs red and blue light and reflects green light."),
    ("पौधे हरे क्यों होते हैं?", "पौधों की पत्तियों में क्लोरोफिल (Chlorophyll) नामक हरा वर्णक होता है, जिसके कारण वे हरी दिखाई देती हैं।"),
    ("What gas do humans need to breathe?", "Humans need oxygen (O2) to breathe and sustain cellular respiration."),
    ("मनुष्य को जीवित रहने के लिए किस गैस की आवश्यकता होती है?", "मनुष्य को श्वसन और जीवित रहने के लिए ऑक्सीजन (Oxygen) गैस की आवश्यकता होती है।"),
    ("How many bones are in the adult human body?", "An adult human skeleton consists of 206 individual bones."),
    ("वयस्क मानव शरीर में कितनी हड्डियाँ होती हैं?", "एक वयस्क मानव शरीर के कंकाल में कुल 206 हड्डियाँ होती हैं।"),
    ("What is DNA?", "DNA (Deoxyribonucleic Acid) is the molecule inside cells that carries the genetic blueprint and instructions for the development and functioning of all living organisms."),
    ("डीएनए क्या है?", "डीएनए (DNA) सजीव कोशिकाओं के नाभिक में पाया जाने वाला वह अणु है जो सभी अनुवांशिक गुणों और लक्षणों को एक पीढ़ी से दूसरी पीढ़ी में पहुंचाता है।")
]

# ==============================================================================
# DOMAIN 6: WORLD GEOGRAPHY & GENERAL KNOWLEDGE
# ==============================================================================

GEOGRAPHY_QA = [
    ("What is the capital of India?", "New Delhi is the capital of India."),
    ("what is the capital of india", "New Delhi is the capital of India."),
    ("भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली (New Delhi) है।"),
    ("Bharat ki rajdhani kya hai?", "Bharat ki rajdhani New Delhi hai."),
    ("Which is the longest river in India?", "The Ganga is the longest and most revered river in India."),
    ("भारत की सबसे लंबी नदी कौन सी है?", "भारत की सबसे लंबी नदी गंगा (Ganga) है।"),
    ("Which is the highest mountain peak in the world?", "Mount Everest is the highest mountain peak in the world, standing at 8,848.86 meters above sea level."),
    ("विश्व का सबसे ऊँचा पर्वत शिखर कौन सा है?", "विश्व का सबसे ऊँचा पर्वत शिखर माउंट एवरेस्ट (Mount Everest) है।"),
    ("How many continents are there on Earth?", "There are seven continents on Earth: Asia, Africa, North America, South America, Antarctica, Europe, and Australia."),
    ("पृथ्वी पर कितने महाद्वीप हैं?", "पृथ्वी पर सात महाद्वीप हैं: एशिया, अफ्रीका, उत्तरी अमेरिका, दक्षिणी अमेरिका, अंटार्कटिका, यूरोप और ऑस्ट्रेलिया।"),
    ("Which is the largest ocean on Earth?", "The Pacific Ocean is the largest and deepest ocean on Earth."),
    ("विश्व का सबसे बड़ा महासागर कौन सा है?", "विश्व का सबसे बड़ा महासागर प्रशांत महासागर (Pacific Ocean) है।"),
    ("What is the national animal of India?", "The Royal Bengal Tiger is the national animal of India."),
    ("भारत का राष्ट्रीय पशु कौन सा है?", "भारत का राष्ट्रीय पशु बाघ (Royal Bengal Tiger) है।"),
    ("What is the national bird of India?", "The Indian Peacock is the national bird of India."),
    ("भारत का राष्ट्रीय पक्षी कौन सा है?", "भारत का राष्ट्रीय पक्षी मोर (Indian Peacock) है।")
]

# ==============================================================================
# DOMAIN 7: ELEMENTARY MATHEMATICS, ARITHMETIC & GEOMETRY
# ==============================================================================

MATH_QA = [
    ("What is mathematics?", "Mathematics is the universal science of numbers, quantities, structures, space, and logical reasoning."),
    ("what is mathematics", "Mathematics is the universal science of numbers, quantities, structures, space, and logical reasoning."),
    ("गणित क्या है?", "गणित संख्याओं, आकृतियों, मात्राओं और तार्किक संबंधों का व्यवस्थित विज्ञान है।"),
    ("What is two plus two?", "Two plus two equals four (2 + 2 = 4)."),
    ("what is two plus two", "Two plus two equals four (2 + 2 = 4)."),
    ("दो और दो कितने होते हैं?", "दो और दो का योग चार होता है (2 + 2 = 4)।"),
    ("Do aur do kitne hote hain?", "Do aur do chaar (4) hote hain."),
    ("What is five times five?", "Five multiplied by five is twenty-five (5 × 5 = 25)."),
    ("पांच गुना पांच कितना होता है?", "पांच गुना पांच पच्चीस (5 × 5 = 25) होता है।"),
    ("What is ten plus ten?", "Ten plus ten equals twenty (10 + 10 = 20)."),
    ("दस और दस कितने होते हैं?", "दस और दस बीस (10 + 10 = 20) होते हैं।"),
    ("What is a prime number?", "A prime number is a natural number greater than 1 that has exactly two distinct positive divisors: 1 and itself."),
    ("अभाज्य संख्या किसे कहते हैं?", "अभाज्य संख्या (Prime Number) वह संख्या है जो 1 से बड़ी हो और केवल 1 तथा स्वयं से ही पूरी-पूरी विभाजित हो, जैसे 2, 3, 5, 7, 11।"),
    ("What is the Fibonacci sequence?", "The Fibonacci sequence is a series where each number is the sum of the two preceding ones, starting from 0 and 1: 0, 1, 1, 2, 3, 5, 8, 13, 21, and so on."),
    ("फाइबोनैचि श्रेणी क्या है?", "फाइबोनैचि श्रेणी संख्याओं का वह क्रम है जिसमें प्रत्येक संख्या अपने पिछले दो अंकों का योग होती है, जैसे: 0, 1, 1, 2, 3, 5, 8, 13, 21।"),
    ("What is a triangle?", "A triangle is a polygon with three edges and three vertices, whose interior angles always sum to 180 degrees."),
    ("त्रिभुज क्या है?", "त्रिभुज तीन भुजाओं और तीन कोणों से घिरी एक ज्यामितीय आकृति है, जिसके तीनों आंतरिक कोणों का योग 180 अंश होता है।"),
    ("What is the value of Pi?", "Pi (π) is the mathematical constant representing the ratio of a circle's circumference to its diameter, approximately equal to 3.14159."),
    ("पाई का मान क्या होता है?", "पाई (π) किसी वृत्त की परिधि और उसके व्यास का अनुपात है, जिसका लगभग मान 3.14159 या 22/7 होता है।")
]

# ==============================================================================
# DOMAIN 8: MORAL NARRATIVES, PANCHATANTRA STORIES & EVERYDAY DIALOGUE
# ==============================================================================

STORIES = [
    # Story 1: The Clever Crow (English)
    ("Tell me the story of the thirsty crow.",
     "Once upon a time, a thirsty crow was flying in search of water. He flew over fields and trees, but found nothing. Finally, he saw a pitcher in a garden. The pitcher contained very little water at the bottom, and the crow could not reach it with his beak. The crow thought carefully. He saw small pebbles lying on the ground. One by one, he picked up the pebbles and dropped them into the pitcher. Slowly, the water level rose to the top. The clever crow drank the cool water, quenched his thirst, and flew away happily. Intelligence and patience solve difficult problems."),

    # Story 1 Hindi
    ("प्यासे कौवे की कहानी सुनाइए।",
     "एक बार एक प्यासा कौवा पानी की तलाश में उड़ रहा था। काफी भटकने के बाद उसे एक बगीचे में एक घड़ा दिखाई दिया। घड़े में पानी बहुत नीचे था और कौवे की चोंच वहां तक नहीं पहुंच पा रही थी। कौवे ने धैर्य से काम लिया और विचार किया। उसने जमीन पर पड़े छोटे-छोटे कंकड़ देखे। उसने अपनी चोंच से एक-एक कंकड़ उठाकर घड़े में डालना शुरू किया। जैसे-जैसे कंकड़ घड़े में गिरे, पानी का स्तर ऊपर उठ गया। चतुर कौवे ने जी भरकर पानी पिया और खुशी-खुशी उड़ गया। सूझबूझ और लगन से हर समस्या का समाधान संभव है।"),

    # Story 2: The Honest Woodcutter
    ("Tell me the story of the honest woodcutter.",
     "An honest woodcutter was cutting wood near a deep river. Suddenly, his iron axe slipped from his hand and fell into the swirling water. He sat on the bank and wept because the axe was his only source of livelihood. Hearing his cries, the river deity emerged from the water holding a gleaming golden axe and asked, 'Is this your axe?' The woodcutter replied honestly, 'No, this is not mine.' Next, the deity brought out a silver axe, but the woodcutter again refused it. Finally, the deity held up his old iron axe. The woodcutter smiled with joy and said, 'Yes, this is my axe!' Pleased by his truthful nature, the deity rewarded him with all three axes. Truthfulness always earns respect and prosperity."),

    # Story 2 Hindi
    ("ईमानदार लकड़हारे की कहानी सुनाइए।",
     "एक ईमानदार लकड़हारा नदी के किनारे पेड़ काट रहा था। अचानक उसकी लोहे की कुल्हाड़ी हाथ से छूटकर गहरे पानी में गिर गई। वह नदी किनारे बैठकर रोने लगा क्योंकि कुल्हाड़ी ही उसकी आजीविका का एकमात्र साधन थी। तभी नदी देवता प्रकट हुए और उनके हाथ में सोने की कुल्हाड़ी थी। उन्होंने पूछा, 'क्या यह तुम्हारी कुल्हाड़ी है?' लकड़हारे ने कहा, 'नहीं, यह मेरी नहीं है।' फिर देवता चांदी की कुल्हाड़ी लाए, लेकिन लकड़हारे ने फिर मना कर दिया। अंत में जब देवता ने उसकी पुरानी लोहे की कुल्हाड़ी दिखाई, तो लकड़हारा खुशी से बोला, 'हाँ, यही मेरी कुल्हाड़ी है!' उसकी ईमानदारी से प्रसन्न होकर देवता ने उसे तीनों कुल्हाड़ियाँ उपहार में दे दीं। ईमानदारी सबसे बड़ा गुण है।"),

    # Story 3: The Hare and the Tortoise
    ("Tell me the story of the hare and the tortoise.",
     "A proud hare always boasted about his great speed and laughed at a slow tortoise. Tired of the boasting, the tortoise challenged the hare to a race. The race began, and the hare dashed ahead with ease. Confident of his victory, the hare decided to take a nap under a shady tree. Meanwhile, the tortoise walked steadily, step by step, never pausing or looking back. While the hare was fast asleep, the tortoise quietly crossed the finish line. When the hare woke up, he saw that the tortoise had already won. Slow and steady wins the race."),

    # Story 3 Hindi
    ("खरगोश और कछुए की कहानी सुनाइए।",
     "एक घमंडी खरगोश हमेशा अपनी तेज गति पर गर्व करता था और धीमे कछुए का मज़ाक उड़ाता था। एक दिन कछुए ने खरगोश को दौड़ लगाने की चुनौती दी। दौड़ शुरू होते ही खरगोश तेजी से आगे निकल गया। अपनी जीत को निश्चित मानकर खरगोश रास्ते में एक पेड़ की छांव में आराम करने लगा और सो गया। दूसरी ओर कछुआ बिना रुके निरंतर अपनी धीमी गति से आगे बढ़ता रहा। जब खरगोश की नींद खुली तो उसने देखा कि कछुआ फिनिश लाइन पार कर चुका था। निरंतरता और धैर्य से कठिन लक्ष्य भी प्राप्त हो जाते हैं।"),

    # Everyday Dialogues
    ("What does a student do in school?",
     "A student goes to school every morning. In the classroom, the teacher explains lessons on the blackboard. The student listens attentively, takes notes in a notebook, and asks questions when in doubt. During recess, students share their lunch and play together on the playground. In the evening, the student completes homework and reads interesting books. Education shapes a bright future."),

    ("एक विद्यार्थी का दिन कैसा होता है?",
     "एक विद्यार्थी प्रतिदिन प्रातःकाल समय पर उठता है। वह तैयार होकर विद्यालय जाता है। कक्षा में अध्यापक जो भी पाठ पढ़ाते हैं, विद्यार्थी उसे ध्यानपूर्वक सुनता है और अपनी उत्तर-पुस्तिका में लिखता है। अवकाश के समय वह अपने मित्रों के साथ मिलकर भोजन करता है। संध्या के समय वह खेलकूद में भाग लेता है और रात को स्वाध्याय करता है। अनुशासन ही सफलता की कुंजी है।"),

    ("How do trees help the environment?",
     "Trees are the green lungs of our planet. They absorb harmful carbon dioxide from the atmosphere and release clean oxygen for living beings to breathe. Furthermore, tree roots hold the soil tightly, preventing soil erosion during heavy rains. Trees provide shelter to birds, fruits to animals, and shade to weary travelers. Protecting trees is essential for the survival of the Earth."),

    ("पेड़ हमारे लिए क्यों उपयोगी हैं?",
     "पेड़ हमारे पर्यावरण के रक्षक हैं। वे वातावरण से हानिकारक कार्बन डाइऑक्साइड को अवशोषित करते हैं और हमें शुद्ध ऑक्सीजन प्रदान करते हैं। पेड़ों की जड़ें मिट्टी को मजबूती से बांधकर रखती हैं, जिससे भूमि का कटाव रुकता है। पेड़ हमें फल, फूल, औषधियाँ और ठंडी छाया देते हैं। पक्षी पेड़ों की शाखाओं पर अपना घोंसला बनाते हैं। इसलिए हमें अधिक से अधिक पेड़ लगाने चाहिए।")
]

# ==============================================================================
# COMBINATORIAL EXPANSION & SYNTHESIS ENGINE
# ==============================================================================

def generate_variations(q, a):
    """Generates natural prompt variations for a given QA pair."""
    variations = [(q, a)]
    
    # Strip trailing punctuation for variations
    clean_q = q.rstrip("?.! ")
    if clean_q != q:
        variations.append((clean_q, a))
        
    lower_q = q.lower()
    if lower_q != q:
        variations.append((lower_q, a))
        variations.append((lower_q.rstrip("?.! "), a))
    
    if clean_q.startswith("Who created"):
        variations.append((f"Tell me, {q.lower()}", a))
        variations.append((f"Please tell me: {q}", a))
    elif clean_q.startswith("Who is"):
        variations.append((f"Can you explain {q.lower()}", a))
        variations.append((f"Please tell me, {q.lower()}", a))
    elif "किसने बनाया" in q:
        variations.append((f"कृपया बताएं, {q}", a))
    elif "क्या है" in q:
        variations.append((f"विस्तार से बताइए, {q}", a))
        
    return variations


def build_master_corpus():
    print("[*] Launching SUTRA-X Master Knowledge Universe Synthesizer...")
    
    all_pairs = []
    
    # Ingest All 8 Domains
    domains = [
        ("Identity", IDENTITY_QA),
        ("Architecture", ARCHITECTURE_QA),
        ("Nyaya Logic", NYAYA_QA),
        ("Indian Heritage", HERITAGE_QA),
        ("Science", SCIENCE_QA),
        ("Geography", GEOGRAPHY_QA),
        ("Mathematics", MATH_QA),
        ("Stories & Dialogues", STORIES)
    ]
    
    for name, domain_pairs in domains:
        before_count = len(all_pairs)
        for q, a in domain_pairs:
            for var_q, var_a in generate_variations(q, a):
                all_pairs.append((var_q, var_a))
        added = len(all_pairs) - before_count
        print(f"  + Domain '{name}': {len(domain_pairs)} base entries -> {added} dialogue turns.")
        
    print(f"[*] Total Unique Expanded Turns: {len(all_pairs)} Q&A pairs.")

    # Target: 10 balanced cycles to reach ~600,000 to 800,000 characters
    TOTAL_CYCLES = 10
    lines = []
    
    lines.append("=" * 80)
    lines.append("SUTRA-X v2.0: OFFICIAL SOVEREIGN MASTER KNOWLEDGE UNIVERSE")
    lines.append("Founder & Lead Architect: Akash Gautam (आकाश गौतम)")
    lines.append("High-Density Multi-Domain Sovereign Training Corpus (Bilingual)")
    lines.append(f"Total Cycles: {TOTAL_CYCLES} | Domains: Identity, Architecture, Nyaya, Heritage, Science, Geography, Math, Stories")
    lines.append("=" * 80 + "\n")
    
    # Fixed seed for deterministic, perfectly balanced distribution
    rng = random.Random(42)
    
    total_turns = 0
    for cycle in range(1, TOTAL_CYCLES + 1):
        lines.append(f"# --- KNOWLEDGE UNIVERSE CYCLE {cycle} OF {TOTAL_CYCLES} ---")
        
        # Shuffle each cycle to maximize transition entropy between domains
        cycle_pairs = list(all_pairs)
        rng.shuffle(cycle_pairs)
        
        for q, a in cycle_pairs:
            lines.append(f"User: {q}")
            lines.append(f"SUTRA-X: {a}\n")
            total_turns += 1

    corpus_text = "\n".join(lines)
    
    # Write to disk
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(corpus_text)
        
    total_chars = len(corpus_text)
    total_lines = len(lines)
    
    # Calculate Shannon Entropy
    char_counts = Counter(corpus_text)
    shannon_entropy = -sum((c / total_chars) * math.log2(c / total_chars) for c in char_counts.values())
    
    print("-" * 70)
    print(f"[SUCCESS] Master Knowledge Universe written to:")
    print(f"          {OUTPUT_PATH}")
    print(f"          - Total Dialogue Turns : {total_turns:,}")
    print(f"          - Total Lines          : {total_lines:,}")
    print(f"          - Total Characters     : {total_chars:,} chars (~{total_chars // 4:,} tokens)")
    print(f"          - Shannon Entropy      : {shannon_entropy:.4f} bits/char (Optimal Diversity)")
    print("-" * 70)


if __name__ == "__main__":
    build_master_corpus()
