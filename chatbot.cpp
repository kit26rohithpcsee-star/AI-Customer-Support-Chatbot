#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <random>




#include <string>
#include <utility>
#include <vector>
using namespace std;

typedef vector<pair<int, double> > Sparse; // (feature index, value)

const vector<string> INTENTS = {
     "greeting", "order_status", "refund", "cancel_order", "payment_issue",
     "account_help", "product_info", "human_agent", "goodbye"};

const vector<vector<string> > DATA = {
     {"hello", "hi there", "good morning", "hey", "hi", "good evening", "hello team", "hey there",
      "good afternoon", "hi I need help"},
     {"where is my order", "track my order", "order status please", "when will my package arrive",
      "has my order shipped", "I want to know my delivery status", "track my parcel",
      "where is my package", "check order status", "how long will delivery take"},
     {"I want a refund", "how do I get my money back", "refund my payment",
      "I need to return this item", "please refund my order", "how can I return a product",
      "money back request", "I want to return my purchase", "start a refund", "return policy please"},
     {"cancel my order", "I want to cancel the order", "please cancel my purchase",
      "how to cancel an order", "stop my order", "cancel the item I bought",
      "I changed my mind cancel it", "cancel order now", "can I cancel my order",
      "I would like to cancel"},
     {"my payment failed", "money was deducted but order not placed", "card declined",
      "payment is not going through", "I was charged twice", "problem with payment",
      "payment error on checkout", "transaction failed", "double charge on my card", "unable to pay"},
     {"I forgot my password", "reset my password", "cannot log in", "login not working",
      "how do I change my email", "unable to sign in", "my account is locked", "update my profile",
      "I can't access my account", "change my password"},
     {"tell me about this product", "what are the features", "is this item in stock",
      "product details please", "what colours are available", "is it available in size M",
      "do you have this in stock", "what is the warranty", "show product specifications",
      "price of this item"},
     {"talk to a human", "connect me to an agent", "I want to speak to a person",
      "customer care number", "transfer me to support staff", "need a real person",
      "let me talk to your manager", "human agent please", "speak with representative",
      "give me live support"},
     {"bye", "thank you goodbye", "see you later", "that is all thanks", "good bye",
      "thanks for your help", "talk to you later", "have a nice day", "bye bye", "thanks that helps"}};

const vector<vector<string> > RESPONSES = {
     {"Hello! How can I help you today?", "Hi there! What can I do for you?"},
     {"Please share your order ID and I will check the delivery status."},
     {"I can help with that. Refunds are processed within 5 to 7 working " "days after the item is returned."},
     {"Sure. Please give me the order ID. Orders can be cancelled before " "they are shipped."},
     {"Sorry about the payment trouble. Any deducted amount is usually " "returned in 3 to 5 days."},
     {"You can reset your password from the login page using the Forgot " "Password link."},
     {"Please tell me the product name and I will share its details and " "availability."},
     {"Connecting you to a support agent. Please wait a moment."},
     {"Thank you for contacting us. Have a nice day!"}};

const string FALLBACK =
     "I am not sure I understood that. Could you rephrase, or type "
     "'agent' to talk to a person?";
const double THRESHOLD = 0.35;

// Lower-case words of two or more letters/digits, then unigrams + bigrams.
vector<string> extractTerms(const string& text) {
     vector<string> words, terms;
     string cur;
     for (size_t i = 0; i <= text.size(); i++) {
           if (i < text.size() && isalnum((unsigned char)text[i]))
                 cur += tolower((unsigned char)text[i]);
           else {
                 if (cur.size() >= 2) words.push_back(cur);
                 cur.clear();
           }
     }
     for (size_t i = 0; i < words.size(); i++) {
           terms.push_back(words[i]);
           if (i + 1 < words.size()) terms.push_back(words[i] + " " + words[i + 1]);
     }
     return terms;
}

class TfidfVectorizer {




     map<string, int> vocab;
     vector<double> idf;
public:
     int size() const { return (int)vocab.size(); }
     void fit(const vector<string>& texts) {
           map<string, int> df;
           for (size_t d = 0; d < texts.size(); d++) {
                 vector<string> t = extractTerms(texts[d]);
                 sort(t.begin(), t.end());
                 t.erase(unique(t.begin(), t.end()), t.end());
                 for (size_t i = 0; i < t.size(); i++) df[t[i]]++;
           }
           double n = (double)texts.size();
           for (map<string, int>::iterator it = df.begin(); it != df.end(); ++it) {
                 vocab[it->first] = (int)idf.size();
                 idf.push_back(log((1.0 + n) / (1.0 + it->second)) + 1.0);
           }
     }
     Sparse transform(const string& text) const {
           map<int, double> tf;
           vector<string> t = extractTerms(text);
           for (size_t i = 0; i < t.size(); i++) {
                 map<string, int>::const_iterator it = vocab.find(t[i]);
                 if (it != vocab.end()) tf[it->second] += 1.0;
           }
           Sparse v;
           double norm = 0;
           for (map<int, double>::iterator it = tf.begin(); it != tf.end(); ++it) {
                 double w = it->second * idf[it->first];        // tf x idf
                 v.push_back(make_pair(it->first, w));
                 norm += w * w;
           }
           norm = sqrt(norm);
           for (size_t i = 0; i < v.size(); i++) v[i].second /= (norm > 0 ? norm : 1);
           return v;
     }
};

class SoftmaxClassifier {
     int K, V;
     vector<vector<double> > W;
     vector<double> b;
public:
     vector<double> proba(const Sparse& x) const {
          vector<double> z(K);
          double mx = -1e300, sum = 0;
          for (int k = 0; k < K; k++) {
                z[k] = b[k];
                for (size_t i = 0; i < x.size(); i++) z[k] += W[k][x[i].first] * x[i].second;
                mx = max(mx, z[k]);
          }
          for (int k = 0; k < K; k++) { z[k] = exp(z[k] - mx); sum += z[k]; }
          for (int k = 0; k < K; k++) z[k] /= sum;
          return z;
     }
     void fit(const vector<Sparse>& X, const vector<int>& y, int classes,
                  int features, int epochs, double lr, double lambda) {
          K = classes; V = features;
          W.assign(K, vector<double>(V, 0.0));
          b.assign(K, 0.0);
          double n = (double)X.size();
          for (int e = 0; e < epochs; e++) {
                vector<vector<double> > gW(K, vector<double>(V, 0.0));
                vector<double> gb(K, 0.0);
                for (size_t s = 0; s < X.size(); s++) {
                       vector<double> p = proba(X[s]);
                       for (int k = 0; k < K; k++) {
                             double err = p[k] - (y[s] == k ? 1.0 : 0.0);
                             gb[k] += err;
                             for (size_t i = 0; i < X[s].size(); i++)
                                   gW[k][X[s][i].first] += err * X[s][i].second;
                       }
                }
                for (int k = 0; k < K; k++) {
                       b[k] -= lr * gb[k] / n;
                       for (int j = 0; j < V; j++)
                             W[k][j] -= lr * (gW[k][j] / n + lambda * W[k][j]);




                }
           }
     }
     int predict(const Sparse& x) const {
           vector<double> p = proba(x);
           return (int)(max_element(p.begin(), p.end()) - p.begin());
     }
};

struct Model { TfidfVectorizer vec; SoftmaxClassifier clf; };

Model train(const vector<string>& texts, const vector<int>& labels) {
   Model m;
   m.vec.fit(texts);
   vector<Sparse> X;
   for (size_t i = 0; i < texts.size(); i++) X.push_back(m.vec.transform(texts[i]));
   m.clf.fit(X, labels, (int)INTENTS.size(), m.vec.size(), 1500, 3.0, 0.001);
   return m;
}

string reply(const Model& m, const string& msg, mt19937& rng,
                  string& intent, double& conf) {
     vector<double> p = m.clf.proba(m.vec.transform(msg));
     int best = (int)(max_element(p.begin(), p.end()) - p.begin());
     conf = p[best];
     if (conf < THRESHOLD) { intent = "fallback"; return FALLBACK; }
     intent = INTENTS[best];
     const vector<string>& r = RESPONSES[best];
     return r[rng() % r.size()];
}

void report(const vector<int>& truth, const vector<int>& pred) {
     int K = (int)INTENTS.size(), N = (int)truth.size(), correct = 0;
     vector<int> tp(K, 0), fp(K, 0), fn(K, 0), sup(K, 0);
     for (int i = 0; i < N; i++) {
           sup[truth[i]]++;
           if (truth[i] == pred[i]) { tp[truth[i]]++; correct++; }
           else { fp[pred[i]]++; fn[truth[i]]++; }
     }
     printf("Test accuracy: %.2f\n\n", (double)correct / N);
     printf("%15s %9s %9s %9s %9s\n", "", "precision", "recall", "f1-score", "support");
     double mp = 0, mr = 0, mf = 0, wp = 0, wr = 0, wf = 0;
     vector<int> order(K);
     for (int k = 0; k < K; k++) order[k] = k;
     sort(order.begin(), order.end(),
             [](int a, int b) { return INTENTS[a] < INTENTS[b]; });
     for (int idx = 0; idx < K; idx++) {
           int k = order[idx];
           double p = tp[k] + fp[k] ? (double)tp[k] / (tp[k] + fp[k]) : 0;
           double r = tp[k] + fn[k] ? (double)tp[k] / (tp[k] + fn[k]) : 0;
           double f = p + r ? 2 * p * r / (p + r) : 0;
           printf("%15s %9.2f %9.2f %9.2f %9d\n", INTENTS[k].c_str(), p, r, f, sup[k]);
           mp += p / K; mr += r / K; mf += f / K;
           wp += p * sup[k] / N; wr += r * sup[k] / N; wf += f * sup[k] / N;
     }
     printf("\n%15s %9s %9s %9.2f %9d\n", "accuracy", "", "", (double)correct / N, N);
     printf("%15s %9.2f %9.2f %9.2f %9d\n", "macro avg", mp, mr, mf, N);
     printf("%15s %9.2f %9.2f %9.2f %9d\n", "weighted avg", wp, wr, wf, N);
}

int main() {
     mt19937 rng(1);
     vector<string> all, trX, teX;
     vector<int> allY, trY, teY;
     mt19937 splitter(42);
     for (size_t k = 0; k < DATA.size(); k++) {            // stratified 70/30 split
           vector<int> idx(DATA[k].size());
           for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
           shuffle(idx.begin(), idx.end(), splitter);
           for (size_t i = 0; i < idx.size(); i++) {
                 const string& s = DATA[k][idx[i]];
                 all.push_back(s); allY.push_back((int)k);
                 if (i < 7) { trX.push_back(s); trY.push_back((int)k); }
                 else      { teX.push_back(s); teY.push_back((int)k); }
           }
     }
     Model model = train(trX, trY);




     vector<int> pred;
     for (size_t i = 0; i < teX.size(); i++)
           pred.push_back(model.clf.predict(model.vec.transform(teX[i])));
     printf("Training examples: %d Test examples: %d\n", (int)trX.size(), (int)teX.size());
     report(teY, pred);

     Model finalModel = train(all, allY);
     const char* tests[] = {"hi", "where is my package", "I need my money back",
           "my card was charged two times", "I cannot login to my account",
           "connect me to someone", "what is the weather today"};
     printf("\nSample conversation\n");
     for (int i = 0; i < 7; i++) {
           string intent; double conf;
           string ans = reply(finalModel, tests[i], rng, intent, conf);
           printf("User : %s\nBot : %s\n           [intent=%s, confidence=%.2f]\n",
                     tests[i], ans.c_str(), intent.c_str(), conf);
     }
     return 0;
}
