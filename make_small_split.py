import pickle

keep = {1,2,3,4,5,6,7,9}

train = pickle.load(open(
r"D:\CoRe-master\MTL-AQA\info\train_split_0.pkl","rb"))

test = pickle.load(open(
r"D:\CoRe-master\MTL-AQA\info\test_split_0.pkl","rb"))

train_new = [x for x in train if x[0] in keep]
test_new = [x for x in test if x[0] in keep]

pickle.dump(
    train_new,
    open(r"D:\CoRe-master\MTL-AQA\info\train_split_small.pkl","wb")
)

pickle.dump(
    test_new,
    open(r"D:\CoRe-master\MTL-AQA\info\test_split_small.pkl","wb")
)

print(len(train_new), len(test_new))