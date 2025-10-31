'''
Vince Michael J. Samson
ID: 04-24-0147
10/6/2025 - Oct.6,2026
Assessment 1: Rule-based AI Expiremnts
'''
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score

df = pd.read_csv('VNL2023.csv')
df= df.fillna(0)
'''
    Load the 2023 Volleyball Nations League data with statistics of professional players. This data set contains per-set information of attacks, blocks, serves, sets, digs, and receptions and real position of players to validate this information.
'''

print("WELCOME TO GOAT SPORTS PREDICTION®")
print("(Game Oriented Analysis Tool)")
print("\nThis version of GOAT is exclusive to the public")

'''
    First position predictor which is based on dictionary-based scoring system and explicit role-based weights. This functionality gathers the player statistics on the individual player and uses volleyball logic:
    
    ~ High setters (>10 assists/set) are seen as distributors of the ball. 
    ~ Liberos are defensive experts that have little no offensive statistics but defensive ones. 
    ~ In attacking positions, it applies weighted scoring which indicates actual volleyball role demands:
       > OH: (Equity scoring focused on both offensive and defense abilities) (passing/digging). 
       > OP: (Attack-heavy ride-side hitter that focuses on defense and offense) 
       > MB: Scoring based on blocking and secondary based on fast attacks.
'''
def vball_pos_1():
    print("Continue by entering the player stats:\n")
    
    try:
        atk = float(input("Attacks: "))
        blk = float(input("Blocks: "))
        srv = float(input("Serves: "))
        ss = float(input("Sets: "))
        dig = float(input("Digs: "))
        rcv = float(input("Receives: "))
    except ValueError:
        print("please enter a valid value \nbruhhh")
        return
    if ss > 10:
        print("GOAT says: SETTER (S)")
        return "S"
    if atk == 0 and blk == 0 and srv == 0 and (dig > 5 or rcv > 3):
        print("GOAT says: LIBERO (L)")
        return "L"
    
    scores = {
        "OH - Outside Hitter": atk * 0.3 + dig * 0.2 + rcv * 0.2,
        "OP - Opposite Hitter": atk * 0.5 + srv * 0.3,
        "MB - Middle Blocker": blk * 0.6 + atk * 0.2,
    }
    pos = max(scores, key=scores.get)
    print(f"GOAT says: {pos}")
    
    return pos

'''
    The vball_pos_2 function uses another strategy to perform volleyball position prediction which intentionally uses other decision thresholds and weighting schemes than vball_pos_1, producing significant performance differences which can be graphically explored using the plotcomparison function. Although both predictors have the same underlying volleyball knowledge, learners of setters with large assist estimates, liberos with high dig and receive estimates, and outside hitters with large weighted scoring prediction estimates as middle blockers, the key parameters are altered in vball_pos_2, which uses a lower setter threshold of 8 assist estimates, more strict libero criteria of high dig and receive estimates, and rebalances the feature weights to highlight serving and blocking respectively. 
    
        These deliberate dissimilarities make sure that when both predictors are tested on exactly the same VNL2023 dataset using matrixtest1 and matrix_test_2 they achieve different scores in accuracy and F1, which allow the comparative visualization to show that even minor changes in the algorithm affect the performance of prediction whilst keeping the same basic volleyball intelligence framework of all functions in the same set.
'''
def vball_pos_2():
    print("Continue by entering the player stats:\n")
    
    try:
        atk = float(input("Attacks: "))
        blk = float(input("Blocks: "))
        srv = float(input("Serves: "))
        ss = float(input("Sets: "))
        dig = float(input("Digs: "))
        rcv = float(input("Receives: "))
    except ValueError:
        print("please enter a valid value \nbruhhh")
        return
    
    # modified so that there is a lower limit for setter
    if ss > 8:  # Changed from 10 to 8
        print("GOAT says: SETTER (S)")
        return "S"
    
    # altered for a more stricter statistic which and has a higher threshold
    if atk == 0 and blk == 0 and srv == 0 and (dig > 6 or rcv > 4):
        print("GOAT says: LIBERO (L)")
        return "L"
    
    # slight offset to the weights to accomodate serves, blocks, and an increase to blocks.
    scores = {
        "OH - Outside Hitter": atk * 0.25 + dig * 0.3 + rcv * 0.25 + srv * 0.2,
        "OP - Opposite Hitter": atk * 0.4 + srv * 0.4 + blk * 0.2,
        "MB - Middle Blocker": blk * 0.7 + atk * 0.3,
    }
    pos = max(scores, key=scores.get)
    print(f"GOAT says: {pos}")
    
    return pos

'''
    The first predictor is accurate tested on real VNL 2023 data. This operation justifies our rule based system by comparing the predictions against the real positions of professional matches. It treats every player of the dataset, and similarly to vballpos_1, it uses the same logic and computes the performance metrics such as accuracy and F1-score.
    
    The F1-macro score is very crucial because it offers equal assessment to all the positions so that one position does not overpower the performance measurement.
'''
def matrix_test_1():
    """Test how accurate our predictor is"""
    print("\nTesting predictor accuracy...")
    
    y_true, y_pred = [], []
    
    for _, player in df.iterrows():
        atk, blk, srv, ss, dig, rcv = player['Attack'], player['Block'], player['Serve'], player['Set'], player['Dig'], player['Receive']
        
        if ss > 10:
            predicted = "S"
        elif atk == 0 and blk == 0 and srv == 0 and (dig > 5 or rcv > 3):
            predicted = "L"
        else:
            scores = {"OH": atk*0.3 + dig*0.2 + rcv*0.2, "OP": atk*0.5 + srv*0.3, "MB": blk*0.6 + atk*0.2}
            predicted = max(scores, key=scores.get)
        
        y_true.append(player['Position'])
        y_pred.append(predicted)
    
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    print(f"Accuracy: {accuracy:.1%} ({sum(1 for t,p in zip(y_true,y_pred) if t==p)}/{len(y_true)} correct)")
    print(f"F1 (macro): {f1_macro:.3f}")
    return accuracy, f1_macro

'''
    Accuracy testing The second predictor implementation that is implemented is the same validation as matrixtest1 and the logic as vball_pos_2, because both predictors operate under identical core volleyball rules, we anticipate almost the same performance results.
    
    This will enable us to confirm that there is no difference in the underlying volleyball intelligence and quality of prediction between coding implementation (dictionary vs list).
'''
def matrix_test_2():
    """Test how accurate our predictor is"""
    print("\nTesting predictor accuracy...")
    
    y_true, y_pred = [], []
    
    for _, player in df.iterrows():
        atk2, blk2, srv2, ss2, dig2, rcv2 = player['Attack'], player['Block'], player['Serve'], player['Set'], player['Dig'], player['Receive']
        
        if ss2 > 8:
            predicted = "S"
        elif atk2 == 0 and blk2 == 0 and srv2 == 0 and (dig2 > 6 or rcv2 > 4):
            predicted = "L"
        else:
            scores = {"OH": atk2*0.25 + dig2*0.3 + rcv2*0.25 + srv2*0.2, 
                      "OP": atk2*0.4 + srv2*0.4 + blk2*0.2, 
                      "MB": blk2*0.7 + atk2*0.3}
            predicted = max(scores, key=scores.get)
        
        y_true.append(player['Position'])
        y_pred.append(predicted)
    
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    print(f"Accuracy: {accuracy:.1%} ({sum(1 for t,p in zip(y_true,y_pred) if t==p)}/{len(y_true)} correct)")
    print(f"F1 (macro): {f1_macro:.3f}")
    return accuracy, f1_macro

'''
    This function compares both matrix test and then displays it in a bar plot showing the accuracy o
'''
def plot_comparison():
    print("\nComparison Chart")
    
    acc1, f1_1 = matrix_test_1()
    print()
    acc2, f1_2 = matrix_test_2()
    
    models = ['Matrix 1', 'Matrix 2']
    accuracy_scores = [acc1, acc2]
    f1_scores = [f1_1, f1_2]
    
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    bars1 = plt.bar(models, accuracy_scores, color=['blue', 'red'])
    plt.title('Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    for bar, score in zip(bars1, accuracy_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.subplot(1, 2, 2)
    bars2 = plt.bar(models, f1_scores, color=['green', 'orange'])
    plt.title('F1 Score Comparison')
    plt.ylabel('F1 Score')
    plt.ylim(0, 1)
    
    for bar, score in zip(bars2, f1_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

'''
    Primary interactive menu system according to which all functions are available to users. This endless cycle lets the coach, analyst, or fan either:
    1-2: Both player position predictors however, process differs from code
    3-4: Check system accuracy with professional data to form confidence with the model.
    5: Exit the system
    6: Exit the system
    
    The menu design helps in both practical and educational validation (scouting).
'''
while True:
    print("\n1. Position Predictor V1")
    print("2. Position Predictor V2") 
    print("3. Test accuracy for V1") 
    print("4. Test accuracy for V2") 
    print("5. Compare both AI's")
    print("6. Exit")
    choice = input("\nChoose option: ")
    
    if choice == "1":
        vball_pos_1()
    elif choice == "2":
        vball_pos_2()
    elif choice == "3":
        matrix_test_1()
    elif choice == "4":
        matrix_test_2()
    elif choice == "5":
        plot_comparison()
    elif choice == "6":
        print("See ya twin")
        break
    else:
        print("You make a lot of wrong choices in life huh?")