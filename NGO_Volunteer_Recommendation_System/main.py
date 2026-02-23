"""CLI entrypoint for the NGO Volunteer Recommendation System.

This script trains a simple classifier (on a tiny provided dataset)
and lets the user type a skill in the terminal to get a recommended NGO.
"""
from model import train_model, predict_skill
import os


def main():
    data_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
    print('Training model on dataset... (this is quick)')
    model = train_model(data_path)
    print('Model trained. Enter a skill to get an NGO recommendation.')

    while True:
        skill = input("Enter your main skill (or type 'quit' to exit): ").strip()
        if not skill:
            print('Please type something (e.g., "teaching", "cooking").')
            continue
        if skill.lower() in ('quit', 'exit'):
            print('Goodbye — thanks for volunteering!')
            break

        recommendation = predict_skill(model, skill)
        print(f"Recommended NGO: {recommendation}\n")


if __name__ == '__main__':
    main()
