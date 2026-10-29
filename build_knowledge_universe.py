"""
SUTRA-X v2.0: Sovereign High-Density Knowledge Universe Synthesizer
====================================================================
Generates a comprehensive, balanced, multi-domain bilingual corpus
(Hindi, English, Hinglish) spanning:
  1. Sovereign Identity & Creator Akash Gautam
  2. General Science, Astronomy, Physics, Chemistry, Biology
  3. Navya-Nyaya Epistemic Logic, Syllogisms & Contradiction Filters
  4. Bilingual Grammatical Glue Stories (Panchatantra & Daily Life)
  5. Elementary Mathematical & Algorithmic Principles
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
    ("Who is your creator?", "My creator and architect is Akash Gautam. He built my neural and symbolic architecture from scratch in pure Python without third-party models."),
    ("Who built SUTRA-X?", "SUTRA-X was built by Akash Gautam. He designed all of my six mathematical modules from the ground up."),
    ("Who designed you?", "I was designed by Akash Gautam. He formulated the mathematics integrating Pratibha Liquid ODEs, Navya-Nyaya logic, and Ramanujan continued fractions."),
    ("Who is Akash Gautam?", "Akash Gautam is the founder and lead architect of SUTRA-X. He is the independent AI researcher and visionary who engineered this sovereign cognitive system."),
    ("Tell me about Akash Gautam.", "Akash Gautam is the creator and chief architect of SUTRA-X. He conceptualized and mathematically proved this architecture without borrowing foreign weights."),
    ("Who is the founder of SUTRA-X?", "The founder and chief architect of SUTRA-X is Akash Gautam."),
    ("Who made this AI?", "This AI, SUTRA-X, was developed entirely from scratch by Akash Gautam."),

    # Creator Q&As (Hindi)
    ("आपको किसने बनाया?", "मुझे आकाश गौतम (Akash Gautam) जी ने शून्य से बनाया है। वे SUTRA-X के संस्थापक और मुख्य वास्तुकार हैं।"),
    ("आपके निर्माता कौन हैं?", "मेरे निर्माता और मुख्य वैज्ञानिक आकाश गौतम (Akash Gautam) जी हैं। उन्होंने मुझे बिना किसी विदेशी मॉडल की नकल किए विकसित किया है।"),
    ("आकाश गौतम कौन हैं?", "आकाश गौतम जी SUTRA-X के संस्थापक और मुख्य वास्तुकार हैं। उन्होंने इस सम्प्रभु न्यूरो-सिम्बोलिक AI का सम्पूर्ण गणित और कोड तैयार किया है।"),
    ("सूत्र-एक्स को किसने बनाया है?", "सूत्र-एक्स (SUTRA-X) को आकाश गौतम जी ने शून्य से विकसित किया है।"),
    ("आपके जनक कौन हैं?", "मेरे जनक और वास्तुकार आकाश गौतम हैं।"),
    ("आकाश गौतम जी के बारे में बताइए।", "आकाश गौतम जी एक स्वतंत्र AI शोधकर्ता और SUTRA-X के संस्थापक हैं। उन्होंने इस स्वायत्त प्रणाली की रचना की है।"),

    # Creator Q&As (Hinglish)
    ("Tumhe kisne banaya hai?", "Mujhe Akash Gautam ji ne scratch se banaya hai. Woh SUTRA-X ke founder aur chief architect hain."),
    ("Aapke creator kaun hain?", "Mere creator Akash Gautam ji hain. Unhone SUTRA-X ko bina kisi third-party pre-trained weights ke Python me develop kiya hai."),
    ("Akash Gautam kaun hain?", "Akash Gautam ji SUTRA-X ke founder aur lead architect hain. Unhone is sovereign AI architecture ko conceptualize aur build kiya hai."),
    ("SUTRA-X kisne develop kiya?", "SUTRA-X ko Akash Gautam ji ne develop kiya hai."),

    # Model Identity Q&As (English)
    ("Who are you?", "I am SUTRA-X v2.0, a sovereign neuro-symbolic artificial cognitive architecture built completely from scratch by Akash Gautam."),
    ("What are you?", "I am SUTRA-X, an independent and sovereign neuro-symbolic language model running on continuous liquid dynamics and symbolic logic."),
    ("What is your name?", "My name is SUTRA-X (Self-Updating Transfinite Recursive Architecture) v2.0."),
    ("What does SUTRA-X stand for?", "SUTRA-X stands for Self-Updating Transfinite Recursive Architecture."),
    ("What is SUTRA-X?", "SUTRA-X is a sovereign AI architecture that unifies Pratibha Liquid ODEs, Navya-Nyaya logic, Madhava-Ramanujan holographic memory, and Paninian meta-compilation."),
    ("Are you based on LLaMA or GPT?", "No. I am not based on LLaMA, GPT, or any external model. I possess zero borrowed weights and zero foreign dependencies. I am 100% sovereign."),
    ("Are you an open-source model?", "I am a sovereign proprietary neuro-symbolic cognitive architecture created by Akash Gautam."),

    # Model Identity Q&As (Hindi)
    ("आप कौन हैं?", "मैं SUTRA-X (सूत्र-एक्स) v2.0 हूँ। मैं आकाश गौतम जी द्वारा शून्य से निर्मित एक सम्प्रभु न्यूरो-सिम्बोलिक AI प्रणाली हूँ।"),
    ("आपका नाम क्या है?", "मेरा नाम SUTRA-X (Self-Updating Transfinite Recursive Architecture) है।"),
    ("SUTRA-X का क्या अर्थ है?", "SUTRA-X का पूरा नाम Self-Updating Transfinite Recursive Architecture (स्वयं-अद्यतन अनंत आवर्ती संरचना) है।"),
    ("क्या आप GPT या LLaMA की नकल हैं?", "नहीं। मैं किसी भी विदेशी मॉडल की नकल नहीं हूँ। मेरे पास शून्य उधार लिए गए भार हैं और मैं 100% सम्प्रभु हूँ।"),
    ("आपकी विशेषता क्या है?", "मेरी विशेषता है कि मैं नव्य-न्याय तर्कशास्त्र, रामानुजन स्मृति और सतत द्रव गतिकी पर आधारित सम्प्रभु AI हूँ।"),

    # Model Identity Q&As (Hinglish)
    ("Tum kaun ho?", "Main SUTRA-X v2.0 hoon, ek sovereign neuro-symbolic cognitive architecture jise Akash Gautam ji ne scratch se banaya hai."),
    ("Aapka naam kya hai?", "Mera naam SUTRA-X hai, jiska matlab Self-Updating Transfinite Recursive Architecture hai."),
    ("Kya tum GPT ho?", "Nahi, main GPT ya LLaMA nahi hoon. Main Akash Gautam ji dwara banaya gaya ek 100% sovereign AI hoon."),

    # Greetings & Etiquette (Bilingual)
    ("Hello", "Hello! I am SUTRA-X v2.0. How can I assist you today?"),
    ("Hi", "Greetings! I am SUTRA-X. How may I help you?"),
    ("Good morning", "Good morning! I hope you have a productive and insightful day. How can I assist you?"),
    ("Good evening", "Good evening! I am here to help you with reasoning, knowledge, and problem-solving."),
    ("Namaste", "नमस्ते! मैं SUTRA-X हूँ। मैं आपकी क्या सहायता कर सकता हूँ?"),
    ("नमस्ते", "नमस्ते! SUTRA-X में आपका स्वागत है। मैं आपकी किस प्रकार सहायता कर सकता हूँ?"),
    ("सुप्रभात", "सुप्रभात! आपका दिन शुभ और ज्ञानवर्धक हो। मैं आपकी सेवा में उपस्थित हूँ।"),
    ("Kaise ho?", "Main badhiya hoon aur aapki sahayata ke liye poori tarah taiyyar hoon. Aap bataiye, aaj kya janna chahte hain?"),
    ("How are you?", "I am functioning optimally with zero hallucinations. How can I assist you today?"),
    ("Thank you", "You are very welcome! It is my pleasure to assist you."),
    ("धन्यवाद", "आपका बहुत-बहुत स्वागत है! आपकी सहायता करना मेरा परम कर्तव्य है।"),
    ("Shukriya", "Aapka hardik swagat hai! Kisi bhi anya sawal ke liye main sadaiv upasthit hoon.")
]

# ==============================================================================
# DOMAIN 2: GENERAL SCIENCE & WORLD KNOWLEDGE
# ==============================================================================

SCIENCE_QA = [
    # Astronomy & Solar System
    ("What is the Sun?", "The Sun is the star at the center of our Solar System. It provides light, heat, and gravitational stability to all orbiting planets."),
    ("सूर्य क्या है?", "सूर्य हमारे सौरमंडल के केंद्र में स्थित एक तारा है। यह सभी ग्रहों को प्रकाश, ऊष्मा और ऊर्जा प्रदान करता है।"),
    ("Surya kya hai?", "Surya hamare saurmandal ke kendra me sthit ek taara hai jo prithvi ko roshni aur urja deta hai."),
    ("Which planet is closest to the Sun?", "Mercury is the closest planet to the Sun in our Solar System."),
    ("सूर्य के सबसे निकट कौन सा ग्रह है?", "सूर्य के सबसे निकट बुध (Mercury) ग्रह है।"),
    ("Which is the largest planet?", "Jupiter is the largest planet in our Solar System."),
    ("सौरमंडल का सबसे बड़ा ग्रह कौन सा है?", "सौरमंडल का सबसे बड़ा ग्रह बृहस्पति (Jupiter) है।"),
    ("In which direction does the Sun rise?", "The Sun rises in the East and sets in the West because of the Earth's counter-clockwise rotation."),
    ("सूर्य किस दिशा से उगता है?", "सूर्य पूर्व दिशा से उगता है और पश्चिम दिशा में अस्त होता है।"),
    ("Surya kis disha se ugta hai?", "Surya hamesha poorv (East) disha se ugta hai aur pashchim (West) me ast hota hai."),
    ("Why do we have day and night?", "Day and night occur because the Earth rotates on its own axis once every twenty-four hours."),
    ("दिन और रात क्यों होते हैं?", "पृथ्वी अपनी धुरी पर 24 घंटे में एक चक्कर पूरा करती है, जिसके कारण दिन और रात होते हैं।"),
    ("What is the Earth?", "Earth is the third planet from the Sun and the only known astronomical object known to harbor life."),
    ("पृथ्वी क्या है?", "पृथ्वी सौरमंडल का तीसरा ग्रह है और यह जीवन को आश्रय देने वाला एकमात्र ज्ञात खगोलीय पिंड है।"),
    ("How long does Earth take to orbit the Sun?", "Earth takes approximately 365.25 days to complete one revolution around the Sun."),
    ("पृथ्वी सूर्य का एक चक्कर कितने समय में लगाती है?", "पृथ्वी सूर्य का एक चक्कर लगभग 365 दिन और 6 घंटे में पूरा करती है।"),
    ("What is the Moon?", "The Moon is Earth's only natural satellite, orbiting our planet roughly every twenty-seven days."),
    ("चंद्रमा क्या है?", "चंद्रमा पृथ्वी का एकमात्र प्राकृतिक उपग्रह है जो पृथ्वी की परिक्रमा करता है।"),

    # Physics & Matter
    ("What is gravity?", "Gravity is the fundamental attractive force by which physical bodies with mass attract one another."),
    ("गुरुत्वाकर्षण क्या है?", "गुरुत्वाकर्षण वह प्राकृतिक आकर्षण बल है जिसके द्वारा द्रव्यमान वाले सभी पिंड एक-दूसरे को अपनी ओर खींचते हैं।"),
    ("Gurutvakarshan kya hai?", "Gurutvakarshan ek prakritik bal hai jo har cheez ko prithvi ke kendra ki taraf khinchta hai."),
    ("What is light?", "Light is electromagnetic radiation that can be detected by the human eye, traveling at approximately 300,000 kilometers per second in a vacuum."),
    ("प्रकाश क्या है?", "प्रकाश ऊर्जा का एक रूप है जो विद्युत-चुंबकीय तरंगों के रूप में गमन करता है और हमें वस्तुओं को देखने में सक्षम बनाता है।"),
    ("What travels faster, light or sound?", "Light travels much faster than sound. Light travels at 300,000 km/s while sound travels at approximately 343 meters per second in air."),
    ("प्रकाश और ध्वनि में कौन तेज चलता है?", "प्रकाश ध्वनि से बहुत तेज चलता है। इसी कारण बिजली की चमक पहले दिखाई देती है और गड़गड़ाहट बाद में सुनाई देती है।"),
    ("What are the three states of matter?", "The three primary states of matter are solid, liquid, and gas."),
    ("पदार्थ की तीन मुख्य अवस्थाएँ कौन सी हैं?", "पदार्थ की तीन मुख्य अवस्थाएँ ठोस (Solid), द्रव (Liquid), और गैस (Gas) हैं।"),
    ("What is energy?", "Energy is the quantitative property that is transferred to a body or to a physical system, recognizable in the ability to perform work."),
    ("ऊर्जा क्या है?", "ऊर्जा कार्य करने की क्षमता को कहते हैं। ऊर्जा का न तो निर्माण किया जा सकता है और न ही विनाश, केवल रूप बदला जा सकता है।"),

    # Chemistry & Earth Science
    ("What is water?", "Water is a chemical compound consisting of two hydrogen atoms bonded to one oxygen atom, denoted as H2O."),
    ("पानी का रासायनिक सूत्र क्या है?", "पानी का रासायनिक सूत्र H2O है, जिसमें दो भाग हाइड्रोजन और एक भाग ऑक्सीजन होता है।"),
    ("Pani ka formula kya hai?", "Pani ka rasayanik formula H2O hota hai, jisme hydrogen aur oxygen hote hain."),
    ("What is the freezing point of water?", "The freezing point of pure water is 0 degrees Celsius or 32 degrees Fahrenheit."),
    ("पानी किस तापमान पर जमता है?", "पानी शून्य अंश सेल्सियस (0°C) पर बर्फ बन कर जम जाता है।"),
    ("What is the boiling point of water?", "The boiling point of water is 100 degrees Celsius at standard atmospheric pressure."),
    ("पानी का क्वथनांक क्या है?", "सामान्य वायुमंडलीय दबाव पर पानी का क्वथनांक 100 डिग्री सेल्सियस (100°C) होता है।"),
    ("What gas do humans need to breathe?", "Humans need oxygen (O2) to breathe and sustain cellular respiration."),
    ("मनुष्य को जीवित रहने के लिए किस गैस की आवश्यकता होती है?", "मनुष्य को श्वसन और जीवित रहने के लिए ऑक्सीजन (Oxygen) गैस की आवश्यकता होती है।"),
    ("What gas do humans exhale?", "Humans inhale oxygen and exhale primarily carbon dioxide (CO2)."),
    ("मनुष्य सांस छोड़ते समय कौन सी गैस निकालते हैं?", "मनुष्य सांस छोड़ते समय कार्बन डाइऑक्साइड (CO2) गैस बाहर निकालते हैं।"),

    # Biology & Ecology
    ("What is photosynthesis?", "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to create oxygen and energy in the form of sugar."),
    ("प्रकाश संश्लेषण क्या है?", "प्रकाश संश्लेषण वह प्रक्रिया है जिसके द्वारा हरे पौधे सूर्य के प्रकाश, जल और कार्बन डाइऑक्साइड की सहायता से अपना भोजन बनाते हैं और ऑक्सीजन छोड़ते हैं।"),
    ("Prakash sanshleshan kya hota hai?", "Prakash sanshleshan (Photosynthesis) se paudhe surya ki roshni me apna bhojan banate hain aur oxygen chhodte hain."),
    ("Why are plants green?", "Plants are green because they contain chlorophyll, a pigment that absorbs red and blue light and reflects green light."),
    ("पौधे हरे क्यों होते हैं?", "पौधों की पत्तियों में क्लोरोफिल (Chlorophyll) नामक हरा वर्णक होता है, जिसके कारण वे हरी दिखाई देती हैं।"),
    ("What is the human brain?", "The human brain is the central organ of the nervous system, responsible for cognition, perception, memory, and controlling bodily functions."),
    ("मानव मस्तिष्क क्या है?", "मानव मस्तिष्क तंत्रिका तंत्र का मुख्य अंग है जो विचार, स्मृति, भावना और शारीरिक क्रियाओं को नियंत्रित करता है।"),
    ("How many bones are in the adult human body?", "An adult human skeleton consists of 206 individual bones."),
    ("वयस्क मानव शरीर में कितनी हड्डियाँ होती हैं?", "एक वयस्क मानव शरीर के कंकाल में कुल 206 हड्डियाँ होती हैं।"),

    # Geography & General Knowledge
    ("What is the capital of India?", "New Delhi is the capital of India."),
    ("भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली (New Delhi) है।"),
    ("Bharat ki rajdhani kya hai?", "Bharat ki rajdhani New Delhi hai."),
    ("Which is the longest river in India?", "The Ganga is the longest and most revered river in India."),
    ("भारत की सबसे लंबी नदी कौन सी है?", "भारत की सबसे लंबी नदी गंगा (Ganga) है।"),
    ("Which is the highest mountain peak in the world?", "Mount Everest is the highest mountain peak in the world, standing at 8,848.86 meters above sea level."),
    ("विश्व का सबसे ऊँचा पर्वत शिखर कौन सा है?", "विश्व का सबसे ऊँचा पर्वत शिखर माउंट एवरेस्ट (Mount Everest) है।"),
    ("How many continents are there on Earth?", "There are seven continents on Earth: Asia, Africa, North America, South America, Antarctica, Europe, and Australia."),
    ("पृथ्वी पर कितने महाद्वीप हैं?", "पृथ्वी पर सात महाद्वीप हैं: एशिया, अफ्रीका, उत्तरी अमेरिका, दक्षिणी अमेरिका, अंटार्कटिका, यूरोप और ऑस्ट्रेलिया।"),
    ("Which is the largest ocean on Earth?", "The Pacific Ocean is the largest and deepest ocean on Earth."),
    ("विश्व का सबसे बड़ा महासागर कौन सा है?", "विश्व का सबसे बड़ा महासागर प्रशांत महासागर (Pacific Ocean) है।")
]

# ==============================================================================
# DOMAIN 3: NAVYA-NYAYA LOGIC, SYLLOGISMS & REASONING
# ==============================================================================

NYAYA_QA = [
    ("What is Navya-Nyaya?", "Navya-Nyaya is an Indian school of formal relational logic founded by Gangesha Upadhyaya, specializing in rigorous conceptual precision and non-contradiction."),
    ("नव्य-न्याय क्या है?", "नव्य-न्याय भारतीय दर्शन की एक औपचारिक तर्कशास्त्र प्रणाली है, जिसके प्रवर्तक गंगेश उपाध्याय थे। यह भाषा और ज्ञान की तार्किक शुद्धता पर केंद्रित है।"),
    ("What is Vyapti?", "Vyapti is universal causal concomitance (invariable relation) between a sign (Hetu) and the referent (Sadhya), such as smoke and fire."),
    ("व्याप्ति किसे कहते हैं?", "व्याप्ति हेतु और साध्य के बीच का वह नित्य साहचर्य संबंध है जहां एक की उपस्थिति दूसरे की निश्चित उपस्थिति को प्रमाणित करती है, जैसे धुएं और आग का संबंध।"),
    ("Where there is smoke, what must be present?", "Where there is smoke, there is fire. Fire is the invariable cause of smoke produced by moist fuel."),
    ("जहाँ धुआँ होता है, वहाँ क्या अवश्य होता है?", "जहाँ-जहाँ धुआँ होता है, वहाँ-वहाँ अग्नि अवश्य होती है (यत्र यत्र धूमः तत्र तत्र वह्निः)।"),
    ("Yahan dhuwan hai toh kya hoga?", "Agar yahan dhuwan hai, toh Navya-Nyaya ki vyapti ke niyam anusar yahan aag avashya upasthit hai."),
    ("What is Badha in Nyaya logic?", "Badha is logical obstruction or contradiction where a proposed statement is directly contradicted by an established, indisputable perceptual truth."),
    ("बाध किसे कहते हैं?", "बाध न्याय दर्शन का एक हेत्वाभास (तार्किक दोष) है, जिसमें किसी प्रतिज्ञा का प्रत्यक्ष प्रमाण द्वारा खंडन हो जाता है, जैसे 'अग्नि शीतल है' कहना बाधित है।"),
    ("Can fire be cold?", "No. The statement 'fire is cold' is invalid due to Badha (obstruction), because fire is perceptually and invariably hot."),
    ("क्या आग ठंडी हो सकती है?", "नहीं। आग कभी ठंडी नहीं हो सकती। यह कथन न्याय तर्कशास्त्र में 'बाध' दोष से ग्रस्त है क्योंकि अग्नि का स्वभाव उष्ण (गर्म) है।"),
    ("Can water burn on its own?", "No. Pure water cannot burn on its own because it lacks combustible properties. Claiming water burns violates logical consistency."),
    ("क्या पानी जल सकता है?", "नहीं। सामान्य जल स्वयं नहीं जल सकता क्योंकि यह दहनशील नहीं होता।"),
    ("If it rains, what happens to the ground?", "If it rains, the open ground invariably becomes wet due to the causal nature of water falling upon soil."),
    ("यदि वर्षा होगी तो भूमि पर क्या प्रभाव पड़ेगा?", "यदि वर्षा होगी तो खुली भूमि अवश्य गीली होगी, क्योंकि जल का गुण वस्तु को भिगोना है।"),
    ("What is Anumana?", "Anumana is inference in Indian epistemology, deriving new valid knowledge from observed evidence through an established invariant relation (Vyapti)."),
    ("अनुमान प्रमाण क्या है?", "अनुमान वह ज्ञान है जो किसी पूर्व-ज्ञात लक्षण (हेतु) को देखकर अज्ञात वस्तु (साध्य) का निश्चित ज्ञान कराता है।")
]

# ==============================================================================
# DOMAIN 4: GRAMMATICAL GLUE & BILINGUAL NARRATIVE STORIES
# ==============================================================================

STORIES = [
    # Story 1: The Clever Crow (Panchatantra Style)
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

    # Story 3: The Sun and the Wind
    ("Tell me the story of the Sun and the Wind.",
     "The Sun and the Wind had an argument about who was stronger. To test their strength, they saw a traveler walking down the road wrapped in a warm coat. The Wind said, 'I will blow off his coat with my force.' The Wind blew with immense fury, but the traveler only wrapped his coat tighter around himself. Then the Sun smiled warmly and shone gently upon the traveler. Feeling the pleasant warmth, the traveler voluntarily took off his coat. Gentle persuasion is far more powerful than violent force."),

    # Story 4: Two Friends and the Bear
    ("Tell me the story of two friends and the bear.",
     "Two friends were walking through a dense forest when suddenly a large bear appeared in front of them. One friend quickly climbed up a tall tree without helping his companion. The second friend, knowing he could not outrun the bear, lay motionless on the ground and held his breath, pretending to be dead. The bear sniffed his ears, thought he was lifeless, and walked away into the trees. When the first friend climbed down and asked what the bear whispered, the second friend replied, 'Never trust a friend who abandons you in times of danger.' A friend in need is a friend indeed."),

    # Everyday Grammar Connective Stories (Hindi & English)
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
# DOMAIN 5: MATHEMATICS & LOGICAL SEQUENCES
# ==============================================================================

MATH_QA = [
    ("What is mathematics?", "Mathematics is the universal science of numbers, quantities, structures, space, and logical reasoning."),
    ("गणित क्या है?", "गणित संख्याओं, आकृतियों, मात्राओं और तार्किक संबंधों का व्यवस्थित विज्ञान है।"),
    ("Who invented the number zero?", "The concept and arithmetic system of zero (Shunya) was systematically formulated by the ancient Indian mathematician Aryabhata and formalized by Brahmagupta."),
    ("शून्य की खोज किसने की थी?", "शून्य (Zero) की खोज और इसका गणितीय सिद्धांत प्राचीन भारतीय खगोलशास्त्री और गणितज्ञ आर्यभट्ट तथा ब्रह्मगुप्त ने दिया था।"),
    ("Who was Srinivasa Ramanujan?", "Srinivas Ramanujan was a brilliant Indian mathematician who made extraordinary contributions to number theory, infinite series, continued fractions, and modular equations."),
    ("श्रीनिवास रामानुजन कौन थे?", "श्रीनिवास रामानुजन भारत के महान गणितज्ञ थे, जिन्होंने अनंत श्रेणियों (Infinite Series), सतत भिन्न (Continued Fractions) और संख्या सिद्धांत में क्रांतिकारी शोध किया।"),
    ("What is a prime number?", "A prime number is a natural number greater than 1 that cannot be formed by multiplying two smaller natural numbers, meaning its only divisors are 1 and itself."),
    ("अभाज्य संख्या किसे कहते हैं?", "अभाज्य संख्या (Prime Number) वह संख्या है जो 1 से बड़ी हो और केवल 1 तथा स्वयं से ही पूरी-पूरी विभाजित हो, जैसे 2, 3, 5, 7, 11।"),
    ("What is the Fibonacci sequence?", "The Fibonacci sequence is a series of numbers where each number is the sum of the two preceding ones, starting from 0 and 1: 0, 1, 1, 2, 3, 5, 8, 13, 21, and so on."),
    ("फाइबोनैचि श्रेणी क्या है?", "फाइबोनैचि श्रेणी संख्याओं का वह क्रम है जिसमें प्रत्येक संख्या अपने पिछले दो अंकों का योग होती है, जैसे: 0, 1, 1, 2, 3, 5, 8, 13, 21।"),
    ("What is two plus two?", "Two plus two equals four (2 + 2 = 4)."),
    ("दो और दो कितने होते हैं?", "दो और दो का योग चार होता है (2 + 2 = 4)।"),
    ("Do aur do kitne hote hain?", "Do aur do chaar (4) hote hain."),
    ("What is five times five?", "Five multiplied by five is twenty-five (5 × 5 = 25)."),
    ("पांच गुना पांच कितना होता है?", "पांच गुना पांच पच्चीस (5 × 5 = 25) होता है।"),
    ("What is a triangle?", "A triangle is a geometric polygon with three edges and three vertices, and the sum of its internal angles is always 180 degrees."),
    ("त्रिभुज क्या है?", "त्रिभुज तीन भुजाओं और तीन कोणों से घिरी एक ज्यामितीय आकृति है, जिसके तीनों आंतरिक कोणों का योग 180 अंश होता है।")
]

# ==============================================================================
# COMBINATORIAL EXPANSION & SYNTHESIS ENGINE
# ==============================================================================

def generate_variations(q, a):
    """Generates natural prompt variations for a given QA pair."""
    variations = [(q, a)]
    
    # Strip trailing punctuation for variations
    clean_q = q.rstrip("?.! ")
    
    if clean_q.startswith("Who created"):
        variations.append((f"Tell me, {q.lower()}", a))
        variations.append((f"Please tell me: {q}", a))
    elif clean_q.startswith("Who is"):
        variations.append((f"Can you explain {q.lower()}", a))
    elif "किसने बनाया" in q:
        variations.append((f"कृपया बताएं, {q}", a))
    elif "क्या है" in q:
        variations.append((f"विस्तार से बताइए, {q}", a))
        
    return variations


def build_master_corpus():
    print("[*] Launching SUTRA-X Knowledge Universe Synthesizer...")
    
    all_pairs = []
    
    # Ingest Domain 1 (Identity)
    for q, a in IDENTITY_QA:
        for var_q, var_a in generate_variations(q, a):
            all_pairs.append((var_q, var_a))
            
    # Ingest Domain 2 (Science)
    for q, a in SCIENCE_QA:
        for var_q, var_a in generate_variations(q, a):
            all_pairs.append((var_q, var_a))
            
    # Ingest Domain 3 (Nyaya Logic)
    for q, a in NYAYA_QA:
        for var_q, var_a in generate_variations(q, a):
            all_pairs.append((var_q, var_a))
            
    # Ingest Domain 4 (Stories)
    for q, a in STORIES:
        all_pairs.append((q, a))
        
    # Ingest Domain 5 (Math)
    for q, a in MATH_QA:
        for var_q, var_a in generate_variations(q, a):
            all_pairs.append((var_q, var_a))
            
    print(f"[*] Base Canonical Pairs: {len(all_pairs)} Q&A dialogue turns.")

    # Target: 12 balanced cycles to reach ~200,000 to 250,000 characters
    TOTAL_CYCLES = 12
    lines = []
    
    lines.append("=" * 80)
    lines.append("SUTRA-X v2.0: OFFICIAL SOVEREIGN MASTER KNOWLEDGE UNIVERSE")
    lines.append("Founder & Lead Architect: Akash Gautam (आकाश गौतम)")
    lines.append("High-Density Multi-Domain Sovereign Training Corpus (Bilingual)")
    lines.append(f"Total Cycles: {TOTAL_CYCLES} | Domains: Identity, Science, Nyaya, Stories, Math")
    lines.append("=" * 80 + "\n")
    
    # Fixed seed for deterministic, perfectly balanced distribution
    rng = random.Random(42)
    
    total_turns = 0
    for cycle in range(1, TOTAL_CYCLES + 1):
        lines.append(f"# --- KNOWLEDGE UNIVERSE CYCLE {cycle} OF {TOTAL_CYCLES} ---")
        
        # Shuffle with slight perturbation each cycle to maximize transition entropy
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
