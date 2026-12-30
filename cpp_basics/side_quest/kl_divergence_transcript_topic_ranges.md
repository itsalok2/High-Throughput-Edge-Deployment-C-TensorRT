# KL Divergence Tutorial - Topic-Based Transcript

## 1. Introduction & Setup `[0:02 - 1:08]`

Welcome to this little tutorial on KL divergence. I will explain what it is and will show you the step by step derivation of its formulation. Simply put, for a given random variable, KL divergence quantifies the difference between two probability distributions. This measure of difference is required when doing variational inference or when we want to represent a sophisticated distribution using a simpler distribution.

Let's say X is our random variable and these are the possible states it could take. P and Q are our probability distributions that we would like to get compared. Note that I have used Theta ($\theta$) to indicate the parameters of distribution P and I have used Phi ($\phi$) for Q. This also shows that KL Divergence does not require that P and Q are of the same type of distribution. For example, P could be the Student distribution that has three parameters and Q could be the Normal distribution that has two parameters.

## 2. Likelihoods & Log-Likelihood Ratio `[1:08 - 2:38]`

Here I'm showing you a way of computing the probability for $x_1$ using both of the probability distributions that we have now. Most of the time these probabilities or likelihoods that we will compute are going to be small numbers which will get multiplied with other small numbers and that may result in rounding to 0. So instead of that we generally compute log likelihood.

Now, one way to understand how similar two entities are is by simply computing the difference. So we can perform a simple subtraction operation here, and if that subtraction results in zero, it means P and Q are identical, otherwise that residual number will give us the measure of our dissimilarity. That said, this is another way to represent our subtraction when we have logs, that is using a fraction. This fraction is called likelihood ratio. And the entire entity, including the log, is therefore called log likelihood ratio. Here I have removed $x_1$ and I've generalized it by using a subscript $i$ in the ratio.

## 3. Primer: Expected Value `[2:38 - 4:29]`

Now this is fine. This gives us a measure of dissimilarity for maybe 1 sample from our random variable. But what we are really interested in is a number that can tell us what is the difference on average between our two probability distributions, that is P and Q. Now I use the word average, but really with random variables we do not think in terms of average. Rather we say what is the expected value of a random variable or what is the central tendency of a random variable.

So here is a very quick primer and recap of expected value of random variables. For random variables, as all states have their respective probability of occurrence, the average should reflect that—that is, samples that have higher chances of occurrence should contribute more towards the average, and this is why we call it the weighted average. And this is how you would do it for a discrete random variable. In this formulation, $x$ is the state of the random variable, and $P(x)$ gives its weight or the contribution towards the average, and you then simply sum up the result. Here the summation is showing that you do this calculation of expected value for a very large number of samples.

Here is shown another formulation which is more general: essentially instead of random variables we are computing the weighted average of a function of random variables. Most of the time you do compute the expectation of a function of random variables, and that is the case for our problem at hand as well, and you will see that. So far we have expected value for discrete random variables. This is how you would do it for a continuous random variable. The difference here is that our summation has been replaced by an integral.

## 4. Deriving KL Divergence `[4:29 - 5:36]`

Now, with the expected value primer out of the way, you should be able to see that our log likelihood ratio is nothing but a function of a random variable, and since we are interested in the average of this function, we should be able to use expectation. So to get its average we need to first weight using the probability of our sample and then simply compute the sum as I showed you earlier.

To be correct, instead of saying average of log likelihood ratio, I should say expected value of log likelihood ratio. And this my friend is what KL divergence is, which we can also express using the expectation symbol. Now, so far I've shown you log likelihood ratio for a discrete random variable. Here is how it would look for a continuous random variable. The difference is that instead of summation we have an integral.

## 5. Computational Challenge & Law of Large Numbers `[5:36 - 7:20]`

This all being said, there is one challenge that we need to address and talk about. The difficult part in this formulation is that for both discrete and continuous cases, we would have a lot of computational problems, and those stem from the infinity that you see in the summation as well as the integral going from minus infinity to infinity. Therefore we need to take help of one more concept to get around it.

Here is another quick sidebar for that concept. The workaround will be made possible with the help of the Law of Large Numbers. Essentially, it is saying that if you have a very large number of samples then the arithmetic mean of those large number of samples would be equivalent to the expected value of the random variable. Key thing to note for you is that $N$ has to be a large number for this approximation to hold true.

This means we can also write the expected value of log likelihood ratio, or simply put KL divergence, as the arithmetic mean, provided we use many samples. Note that this holds true for both discrete random variables as well as continuous random variables, so we can use the same approximation. Here $D$ on the left hand side stands for Divergence, and KL you know what it is now.

## 6. Forward KL vs. Reverse KL (Asymmetry) `[7:20 - 8:55]`

So far we've made our samples using P and got this formulation of divergence. But what if we wanted to do it the Q way? Then in that case, as should be clear, these two formulations will give you different values for the same P and Q. P and Q have not changed, yet these formulations are going to give you a different measure, and this is the reason why we do not call it a distance—because it's an asymmetric measure, and hence the usage of the word divergence.

There is also a name for these two divergences and it depends on which one is your reference and which one is your approximation. Generally we use P for the reference distribution and Q for the approximation. So the first one will be called the forward KL and the other one will be called the reverse KL. The next obvious question that should occur to you is which one should you use when, since these give you different measures of similarity. And the short answer to that is that it depends on your application. But let me show you a small example so that you can see the different behaviors that these two KL divergences have.

## 7. Toy Example: Multimodal Distribution & Use Cases `[8:55 - 10:29]`

Here I'm showing the plot of synthetic data that I generated. Since it has two peaks, it's a multimodal distribution. Essentially, I added two Gaussian distributions to get this one. Now our task is to approximate it using a univariate normal distribution Q. I will first show the result that I got when I used forward KL. As you can see, the approximation using forward KL sits somewhere in the middle of the two peaks, and hence we say that it has a mean-seeking behavior.

Now when I ran reverse KL, the approximation Q got zoned in on one of the peaks, and hence we say that it's a mode-seeking behavior. Which one is better? It would be a tad bit difficult to answer now. One way I can justify that reverse KL is better here, at least for this toy example, is because it is at least picking up the main mode of the distribution.

Now, most of the time when you are doing density estimation and using variational inference, you do use reverse KL. Forward KL is used a lot in machine learning, but you do not see the name forward KL quite often because it is being used indirectly. For example, when you use cross entropy loss in your classification model, you are using forward KL indirectly, or at least a component of the KL divergence.

## 8. Note on Information Theory & Outro `[10:29 - 11:24]`

And this brings us to the end of our little tutorial. But some of you are wondering, what about the information theoretic perspective? Some of you may know that KL divergence is called relative entropy as well. The reason I have not explained that aspect is because for that you need to first know entropy. I do plan to do some tutorials on that and then I would provide the information theory view of KL divergence. If you're curious you can read it in the article linked in the description, which provides an in-depth explanation of entropy from a few different perspectives as well as the notion of relative and cross entropy.