import os
import random
import pandas as pd

# Define genres
GENRES = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi']

# Rich vocabulary for each genre to build diverse plots
VOCABULARY = {
    'Action': {
        'protagonist': ['grizzled detective', 'retired special ops agent', 'elite assassin', 'rogue mercenary', 'expert martial artist', 'undercover cop', 'disgraced bodyguard', 'former navy seal'],
        'antagonist': ['a ruthless syndicate leader', 'a corrupt politician', 'a rogue military general', 'an international terrorist cell', 'a powerful crime lord', 'a treasonous double agent'],
        'setting': ['the neon-lit streets of Tokyo', 'an abandoned industrial warehouse', 'a high-security skyscraper', 'the dense Amazon jungle', 'a high-speed runaway train', 'a highly fortified military base'],
        'trigger': ['their family is taken hostage', 'a massive conspiracy is uncovered', 'their former partner is murdered', 'a deadly weapon of mass destruction is stolen', 'they are framed for a crime they did not commit'],
        'conflict': ['engage in high-stakes car chases and intense gunfights', 'infiltrate a heavily guarded facility', 'fight their way through waves of armed mercenaries', 'dismantle a global terror network', 'race against time to defuse a bomb'],
        'resolution': ['delivering justice and saving the city', 'exposing the corrupt organization to the world', 'confronting their nemesis in a final, explosive showdown', 'reclaiming their honor and securing safety for their family']
    },
    'Comedy': {
        'protagonist': ['two mismatched roommates', 'a quirky high school teacher', 'a socially awkward accountant', 'a bumbling mall security guard', 'a cynical wedding planner', 'an eccentric family man', 'two dim-witted best friends'],
        'antagonist': ['their snobbish boss', 'a demanding mother-in-law', 'a rival high school clique', 'a strict apartment landlord', 'an overly competitive neighbor', 'a series of hilarious misfortunes'],
        'setting': ['a chaotic family road trip', 'a high-profile corporate retreat', 'a disastrous high school reunion', 'a hectic summer camp', 'a chaotic wedding reception', 'a small-town bakery'],
        'trigger': ['they accidentally win a lottery ticket', 'a simple misunderstanding spirals out of control', 'they are forced to look after a mischievous pet', 'they lie on their resume to get a dream job', 'they enter a local talent competition'],
        'conflict': ['get caught in a web of hilarious lies and slapstick situations', 'struggle with awkward social encounters and physical comedy', 'create absolute chaos wherever they go', 'try to cover up their mistakes with increasingly absurd schemes'],
        'resolution': ['learning a heartwarming lesson about friendship', 'resolving the chaos and finding humor in their mistakes', 'winning over their critics and saving the day', 'realizing that being true to oneself is what matters most']
    },
    'Drama': {
        'protagonist': ['a struggling single mother', 'an aging classical pianist', 'a young boy growing up in a divided town', 'a recovering addict', 'a dedicated public defense lawyer', 'a grief-stricken widow', 'an ambitious young journalist'],
        'antagonist': ['their estranged father', 'systemic injustice', 'a painful secret from the past', 'the challenges of a terminal illness', 'a hostile corporate takeover', 'their own internal doubts and regrets'],
        'setting': ['a quiet coal-mining town', 'a bustling metropolitan courtroom', 'a dusty family-run farm', 'a rehabilitation center', 'the emotional confines of a family home', 'a local community center'],
        'trigger': ['an unexpected family tragedy occurs', 'they discover a long-buried family secret', 'a life-changing diagnosis is delivered', 'they are forced to make a difficult ethical choice', 'an old friend reappears after decades'],
        'conflict': ['navigate complex emotional relationships and personal struggles', 'confront deep-seated prejudices and social barriers', 'grapple with grief, forgiveness, and healing', 'make sacrifices for the people they love', 'fight a quiet battle for self-respect'],
        'resolution': ['finding a sense of inner peace and closure', 'rebuilding broken family ties', 'inspiring their community to stand together', 'accepting the past and moving forward with hope']
    },
    'Horror': {
        'protagonist': ['a skeptical paranormal investigator', 'a group of teenage campers', 'a young family moving into a new home', 'a lone night-shift worker', 'an adventurous group of urban explorers', 'a researcher studying ancient folklore'],
        'antagonist': ['a vengeful demonic entity', 'a sinister masked killer', 'an ancient cursed artifact', 'a shape-shifting creature', 'a malevolent cult', 'a house with a bloody history'],
        'setting': ['a secluded cabin in the woods', 'a dilapidated asylum', 'a creepy gothic mansion', 'a fog-shrouded historic town', 'a labyrinth of underground tunnels', 'an isolated research station'],
        'trigger': ['they mistakenly recite an ancient incantation', 'they ignore local warnings and explore a forbidden area', 'unexplainable supernatural events begin to occur', 'a terrifying storm cuts off all communication', 'they discover a hidden room filled with strange symbols'],
        'conflict': ['are terrorized and hunted one by one', 'struggle to survive a night of sheer terror', 'uncover the dark, gruesome history of the entity', 'try to escape the haunted location before they are consumed', 'perform a dangerous ritual to banish the evil force'],
        'resolution': ['surviving the night, though forever scarred by the trauma', 'sealing the demonic entity back into the darkness', 'escaping as the cabin burns behind them', 'realizing the nightmare is far from over']
    },
    'Romance': {
        'protagonist': ['a cynical book publisher', 'a charming small-town baker', 'a free-spirited landscape artist', 'a dedicated pediatric cardiologist', 'an ambitious city architect', 'a hopeless romantic librarian'],
        'antagonist': ['their career-focused ex-fiance', 'a long-distance job offer', 'a family feud dating back generations', 'their own fear of commitment', 'the fast-paced demands of city life', 'a major class difference'],
        'setting': ['a picturesque coastal town in Italy', 'a cozy bookstore in Paris', 'a bustling flower shop in New York', 'a beautiful vineyard in Napa Valley', 'a charming winter ski resort', 'a quiet lakeside cabin'],
        'trigger': ['they bump into each other at a crowded coffee shop', 'they are forced to work together on a project', 'they participate in a mutual friend\'s wedding', 'they write letters to an anonymous pen pal', 'a snowstorm strands them together'],
        'conflict': ['slowly fall in love despite their different outlooks on life', 'navigate misunderstandings and emotional vulnerabilities', 'spend long nights talking about their dreams and pasts', 'realize they are perfect for each other despite the obstacles'],
        'resolution': ['sharing a passionate kiss in the rain', 'deciding to leave the corporate life to be together', 'confessing their love at the airport just in time', 'building a happy future together in the small town']
    },
    'Sci-Fi': {
        'protagonist': ['a brilliant astrophysicist', 'a weary space salvage captain', 'a rebellious cybernetic engineer', 'a scientist researching time travel', 'an astronaut stranded on Mars', 'a detective in a futuristic metropolis'],
        'antagonist': ['a rogue artificial intelligence', 'a hostile alien species', 'a corrupt megacorporation controlling resources', 'a catastrophic temporal paradox', 'a dying star threatening the solar system'],
        'setting': ['a high-tech colony on Jupiter\'s moon', 'a massive space station in deep orbit', 'a cyberpunk city dominated by holograms', 'a desolate alien planet', 'a secret underground research facility', 'a spaceship traveling at warp speed'],
        'trigger': ['they receive an anomalous signal from deep space', 'an experiment with a quantum drive goes wrong', 'they discover a hidden colony of androids', 'a mysterious alien artifact is activated', 'a virus threatens to disable the ship\'s life support'],
        'conflict': ['unravel the mysteries of quantum physics and alien biology', 'fight to prevent the rogue AI from hacking the network', 'explore deep space anomalies and parallel dimensions', 'deploy advanced technologies to save humanity', 'make first contact with a sentient lifeform'],
        'resolution': ['opening a new wormhole to save human colony ships', 'shutting down the central core of the rogue AI', 'discovering the secret that unites all organic life', 'looking out at a new star system with hope for the future']
    }
}

# Unique movie title adjectives and nouns to generate interesting names
TITLE_WORDS = {
    'adj': ['Shadow', 'Silent', 'Golden', 'Lost', 'Dark', 'Broken', 'Midnight', 'Quantum', 'Whispering', 'Terminal', 'Bitter', 'Infinite', 'Savage', 'Chamber', 'Neon', 'Echoing'],
    'noun': ['Justice', 'Laughter', 'Destiny', 'Legacy', 'Nightmare', 'Whisper', 'Horizon', 'Heart', 'Code', 'Shadows', 'Promise', 'Alliance', 'Void', 'Symphony', 'Protocol', 'Escape']
}

def generate_movie_plot(genre):
    vocab = VOCABULARY[genre]
    p = random.choice(vocab['protagonist'])
    a = random.choice(vocab['antagonist'])
    s = random.choice(vocab['setting'])
    t = random.choice(vocab['trigger'])
    c = random.choice(vocab['conflict'])
    r = random.choice(vocab['resolution'])
    
    # Capitalize the first letter of the protagonist for sentence start
    p_cap = p[0].upper() + p[1:]
    
    # Assemble templates
    templates = [
        f"{p_cap} in {s} finds their life turned upside down when {t}. As they confront {a}, they must {c}, eventually {r}.",
        f"Set in {s}, this gripping story follows a {p} who is forced into action after {t}. Confronted by {a}, they {c} in a bid for {r}.",
        f"When {t}, a {p} living in {s} is thrust into a dangerous conflict involving {a}. To survive, they {c}, leading to a powerful climax where they succeed by {r}."
    ]
    
    return random.choice(templates)

def generate_movie_title(genre):
    # Base genre-aligned words
    genre_keywords = {
        'Action': ['Bullet', 'Target', 'Trigger', 'Force', 'Strike', 'Rogue', 'Hunter', 'Deadly'],
        'Comedy': ['Crazy', 'Funny', 'Oops', 'Double', 'Mess', 'Trouble', 'Laugh', 'Giggly'],
        'Drama': ['Tears', 'Silent', 'Family', 'Road', 'River', 'Forgiven', 'Life', 'Wind'],
        'Horror': ['Dark', 'Scream', 'Curse', 'Ghost', 'Blood', 'Shadow', 'Fear', 'Dead'],
        'Romance': ['Love', 'Heart', 'Kiss', 'Sweet', 'Starry', 'Summer', 'Rose', 'Affair'],
        'Sci-Fi': ['Star', 'Quantum', 'Galaxy', 'Nexus', 'Cyber', 'Void', 'Chronicles', 'Orbit']
    }
    
    w1 = random.choice(genre_keywords[genre])
    w2 = random.choice(TITLE_WORDS['noun'])
    
    formats = [
        f"The {w1} of {w2}",
        f"{w1} {w2}",
        f"{w2}: {w1}",
        f"Beyond the {w1}"
    ]
    return random.choice(formats)

def main():
    print("Generating movie plot dataset...")
    movies = []
    
    # Generate 200 movies per genre to make a balanced dataset of 1,200 movies
    num_per_genre = 200
    
    # Maintain a set of titles to ensure uniqueness
    generated_titles = set()
    
    for genre in GENRES:
        for _ in range(num_per_genre):
            title = generate_movie_title(genre)
            # Ensure unique titles
            while title in generated_titles:
                title = generate_movie_title(genre)
            generated_titles.add(title)
            
            plot = generate_movie_plot(genre)
            movies.append({
                'title': title,
                'genre': genre,
                'plot': plot
            })
            
    # Shuffle the dataset
    random.shuffle(movies)
    
    # Convert to DataFrame
    df = pd.DataFrame(movies)
    
    # Ensure directory exists
    os.makedirs('data', exist_ok=True)
    
    # Save to CSV
    output_path = 'data/movies.csv'
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {len(df)} movies and saved to {output_path}")
    print(df.head())

if __name__ == '__main__':
    main()
