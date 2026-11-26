# Generative Adversarial Networks on MNIST

Disha Deshmukh. CS667 Machine Learning, Fall 2026. 2026-11-26.

The code is in the submitted zip and in the private GitHub repo `dishd123/gan-from-scratch`. `bash run_all.sh` rebuilds every result in this report.

## 1. Introduction to GANs

A generative adversarial network (GAN) learns to produce new samples that resemble its training data (Goodfellow et al., 2014). It trains two neural networks against each other. The generator G maps a vector of random numbers z to an image. The discriminator D maps an image to the probability that it is real. D is trained to tell real images from G's images, and G is trained to produce images that D accepts as real. G never sees a real image; it learns only from D's response to its own images.

The two networks play a minimax game: D maximizes V(D, G) = E[log D(x)] + E[log(1 - D(G(z)))] and G minimizes it. If G reproduced the data distribution exactly, the best D could do would be to output 0.5 for every image. D's loss would then be 2 ln 2 = 1.386 and G's loss ln 2 = 0.693. In practice G minimizes -log D(G(z)) instead of log(1 - D(G(z))). Early in training D rejects every fake, and the second form then gives G almost no gradient.

I trained a GAN on MNIST (LeCun et al., 1998): 60,000 grayscale images of handwritten digits, 28 x 28 pixels, scaled to [-1, 1]. I built a fully connected baseline and evaluated its quality and diversity. I then compared it with a DCGAN-style convolutional version, and extended it into a conditional GAN that draws a requested digit.

## 2. The generator and the discriminator

Both baseline networks are fully connected; Table A1 in the appendix lists every layer with its output shape and parameter count. G maps the 100-number noise vector through Linear layers of 256, 512 and 1024 units to 784 outputs, reshaped into a 1 x 28 x 28 image; it has 1,489,936 parameters. D flattens the image and maps it through Linear layers of 512 and 256 units to one output; it has 533,505 parameters.

G follows the recommended design: a 100-number input, fully connected layers and ReLU in the hidden layers. Its Tanh output puts every pixel in [-1, 1], the range of the normalized data. I made one change to it: a BatchNorm layer after each hidden Linear layer of G. BatchNorm normalizes each unit's input over the batch to zero mean and unit variance (Ioffe and Szegedy, 2015). Radford et al. (2016) found it critical for deep generators to begin learning, and found that it kept G from collapsing all samples to a single point. D uses LeakyReLU with slope 0.2, so a unit with a negative input still passes a gradient back to G. Its Sigmoid output gives binary cross-entropy the probability it needs.

## 3. Training procedure and hyperparameters

For each batch of 128 real images x, the training loop:

1. draws 128 noise vectors z from a standard normal distribution and generates 128 fake images G(z);
2. updates D once on BCE(D(x), 1) + BCE(D(G(z)), 0), with the fake images detached so that this step cannot change G;
3. updates G once on BCE(D(G(z)), 1), the non-saturating loss;
4. records both losses and D's mean output on the real and on the fake batch.

Step 2 does the assignment's steps 1 and 3 as one D update on the sum of the real and the fake loss. After each epoch, G, in evaluation mode, turns the same 64 fixed noise vectors into images, saved as one grid. Table 2 lists the settings.

Table 2. Hyperparameters.

| Setting | Value | Reason |
| --- | --- | --- |
| Learning rate, both networks | 0.0002 | Suggested value, for the Adam optimizer (Kingma and Ba, 2015); DCGAN found 0.001 too high |
| Adam beta1 | 0.5 | Suggested value; DCGAN found the default 0.9 made training oscillate |
| Batch size | 128 | Suggested value; 469 updates per epoch |
| Epochs | 20 | Suggested value; most of the 64 samples were readable digits by epoch [fill in: the first such epoch], and 20 epochs took [fill in: train_seconds from outputs/baseline/config.json] seconds |
| Latent size | 100 | Suggested value |
| Loss | Binary cross-entropy | As specified |
| Random seed | 0 | Fixes the starting weights, the noise and the batch order |

I kept every suggested value. The learning rate, beta1, batch size and latent size are the values DCGAN used (Radford et al., 2016), and with them the losses in section 4 [fill in: stayed near the balance values / moved away from them]. Keeping them also makes the experiment in section 7 a clean comparison with the recommended design.

Reproducibility. Seed 0 fixes training and the classifier of section 6, seed 1 the 1,000 evaluation images, and seed 7 the ten images of section 10. I deleted every output and reran `bash run_all.sh`: [fill in: every image and number came back identical, and only the recorded training times changed / list what changed].

## 4. Loss curves

<img src="../outputs/baseline/losses.png" width="70%">

Figure 1. Baseline training curves. Left: the loss of each batch (faint) and of each epoch (dots). The dotted lines are the balance values, 1.386 for D and 0.693 for G. Right: D's mean output on real images, D(x), and on generated images, D(G(z)).

[fill in, 4 to 6 sentences, from Figure 1. Answer in order. (1) What happened in the first epochs? (2) Where did the epoch means settle, against the dotted balance lines? (3) Did either loss run away? (4) How wide are the batch-to-batch swings? (5) Did D(x) and D(G(z)) stay near 0.5? (6) Do the curves indicate stable training? (7) In one sentence, why does the loss alone not show image quality? Point to Figure 2.]

## 5. Generated-image results

<img src="../outputs/baseline/progress.png" width="100%">

Figure 2. The same 64 noise vectors after epochs 1, 5, 10, 15 and 20.

<img src="../outputs/baseline/final_64.png" width="38%">

Figure 3. 64 images generated from new noise after the last epoch.

[fill in, 4 to 6 sentences. Answer in order. (1) Figure 2: how do the samples change from epoch 1 to 20? (2) Figure 3: how many of the 64 can you read as a digit? (3) Which digits are generated best and worst? Figure A1 in the appendix shows them by digit. (4) Are some digits missing or repeated? (5) Which artifacts remain, such as stray white specks, broken strokes or blobs?]

## 6. Training stability and diversity

Stability. [fill in, 2 sentences: restate section 4's verdict on stability, then say whether the Figure 2 samples improved at every saved epoch or got worse at one.]

To label generated images, I trained a small convolutional classifier on real MNIST. It has two 3 x 3 convolution layers with 32 and 64 filters, each followed by max pooling, and two Linear layers; it trained for 3 epochs with Adam at learning rate 0.001. It is [fill in: test accuracy printed by src/classifier.py]% accurate on the 10,000 test images. I compared 1,000 generated images with the first 1,000 MNIST test images.

Table 3. Quality and diversity of the baseline, from outputs/baseline/metrics.json.

| Number | Generated | Real MNIST |
| --- | --- | --- |
| Classifier score (1 to 10) | [fill in] | [fill in] |
| Mean classifier confidence | [fill in] | [fill in] |
| Mean nearest-neighbour distance | [fill in] | [fill in] |
| Pairs closer than the closest real pair | [fill in] | - |
| Rarest digit (count of 1,000) | [fill in: digit (count)] | [fill in] |
| Commonest digit (count of 1,000) | [fill in: digit (count)] | [fill in] |

<img src="../outputs/baseline/class_distribution.png" width="50%">

Figure 4. Digit mix of the 1,000 generated and the 1,000 real images. An even mix is 10% each.

The classifier score is the Inception Score (Salimans et al., 2016), computed with my classifier in place of the Inception network. It is the exponential of the mean Kullback-Leibler (KL) divergence between each image's predicted digit probabilities and the digit mix of the whole set. It runs from 1 to 10. It is high only when the classifier is sure of each image's digit and all ten digits are equally common. The nearest-neighbour distance is the mean pixel distance from each image to the most similar other image in its set. MNIST is not evenly mixed: 11.2% of its training images are 1s and 9.0% are 5s, so a digit's expected count in 1,000 images runs from 90 to 112. By chance alone, one of the ten counts lands 19 or more from its expected value in about one run in three, and 27 or more in fewer than one run in twenty.

[fill in, 5 to 7 sentences. Answer in order. (1) Class distribution: are all ten digits present? For the most over- and under-represented digits, give the generated and real counts side by side (Figure 4) and compare each with its expected count; a gap of 27 or more is beyond chance. (2) Visual similarity: how do the generated rows of Figure A1 compare with the real rows, and what do the gaps in confidence and classifier score say? (3) Repeated patterns: how does the nearest-neighbour distance compare with the real set, what is the near-copy count, and what does Figure A2 show, including any stray speck in the same place in different images? (4) Does the model show mode collapse?]

## 7. Additional experiment: convolutional layers

Change. I replaced the fully connected layers of both networks with DCGAN-style convolutional layers (Radford et al., 2016). G maps the noise through a Linear layer to 256 feature maps of 7 x 7. Two transposed convolutions with stride 2 grow them to 14 x 14 and then 28 x 28. A 3 x 3 convolution with Tanh then gives the image. G has 1,948,545 parameters, against 1,489,936 in the baseline G. D's two convolutions with stride 2 and LeakyReLU shrink the image from 28 x 28 to 14 x 14 to 7 x 7. A Linear layer and a Sigmoid follow; D has 138,561 parameters. As in the baseline, only G uses BatchNorm. DCGAN also uses it in D. I left it out, so that D differs from the baseline D only in its layers and their starting weights. Both networks use DCGAN's weight initialization, a normal distribution with standard deviation 0.02. Every setting in Table 2 stayed the same.

Reason. A fully connected layer treats the pixels as an unordered list, so it has to learn each stroke at each position separately. A convolution reuses one small filter at every position and always sees neighbouring pixels together, which suits the local strokes of a digit. I expected cleaner strokes and fewer stray specks.

Comparison. Table 4 compares the two runs, with the real images as the reference.

Table 4. Baseline against the convolutional GAN, from outputs/comparison/metrics.md.

[fill in: paste the whole table from outputs/comparison/metrics.md here]

<img src="../outputs/comparison/samples.png" width="55%">

Figure 5. Last-epoch samples from the same fixed noise: baseline (left) and convolutional (right).

[fill in, 4 to 6 sentences. Answer in order. (1) Figure 5 and outputs/conv/by_digit.png: how do strokes, specks and shapes differ? (2) Table 4: how do the classifier score, confidence and digit counts differ? (3) Figure A3 in the appendix: how do the two runs' losses differ? (4) What does it cost? Give the two training times from Table 4.]

Conclusion. [fill in, 2 to 3 sentences: did the change do what you expected, and by how much? Say which result you credit to the convolutions, noting that the layers and the initialization changed together (section 8). Is the gain worth the extra training time?]

## 8. Limitations and possible improvements

- Each design was trained once, with one seed. By chance alone, one of the ten digit counts moves 19 or more from its expected value in about one run in three. The classifier score also changes between seeds, so a small difference between the two runs may not repeat. Training 3 to 5 seeds and reporting the spread would settle it.
- Every quality and diversity number depends on my classifier. It is [fill in: the test accuracy from section 6]% accurate on real test digits. It must also put every image, even a malformed one, into one of the ten classes.
- Pixel distance catches near-copies, but it treats a shift of one pixel as a large change. It therefore misses two images of the same style drawn a little apart.
- I did not compute the standard GAN metric, the Fréchet Inception Distance (Heusel et al., 2017), which compares feature statistics from a large pretrained network.
- The experiment changed the layers and their initialization together, so it measures the DCGAN-style design as a whole, not convolution alone.
- 20 epochs is short. The next things to try are longer training, one-sided label smoothing (Salimans et al., 2016), and the Wasserstein loss with gradient penalty (Gulrajani et al., 2017).

## 9. Conclusion

[fill in, 3 to 4 sentences: what was built; the headline quality and diversity result, with its numbers; the experiment's result, with its numbers; the main lesson about reading GAN losses.]

## 10. Bonus: conditional GAN

The conditional GAN (Mirza and Osindero, 2014) gives both networks the digit label. The label is a one-hot vector of 10 numbers. It is appended to the noise for G, which makes 110 inputs, and to the flattened image for D, which makes 794. The layers are otherwise the baseline's. Real images are paired with their true labels, and fake images with the label G was asked for. G can then fool D only by drawing the requested digit. Training used the baseline's settings. Figure A4 in the appendix shows ten images for every digit.

<img src="../outputs/cgan/ten_7s.png" width="80%">

Figure 6. Ten images generated with the label 7, each from new noise.

[fill in, 2 to 3 sentences, from outputs/cgan/metrics.json. Answer in order. (1) What share of the 1,000 requested digits does the classifier read as the requested digit? (2) Which digits have the lowest and highest share? Each share comes from 100 images, so it moves by about 6 points by chance. (3) In Figure 6, what count of the ten images read as a 7 (ten_7s_read_as), and how do they vary in slant, thickness and style?]

## Appendix: supporting tables and images

Table A1. Baseline networks.

| Network | Layers | Output shape | Parameters |
| --- | --- | --- | --- |
| G | Linear 100 to 256, BatchNorm, ReLU | 256 | 26,368 |
| G | Linear 256 to 512, BatchNorm, ReLU | 512 | 132,608 |
| G | Linear 512 to 1024, BatchNorm, ReLU | 1024 | 527,360 |
| G | Linear 1024 to 784, Tanh, reshape | 1 x 28 x 28 | 803,600 |
| G | Total | | 1,489,936 |
| D | Flatten | 784 | 0 |
| D | Linear 784 to 512, LeakyReLU (slope 0.2) | 512 | 401,920 |
| D | Linear 512 to 256, LeakyReLU (slope 0.2) | 256 | 131,328 |
| D | Linear 256 to 1, Sigmoid | 1 | 257 |
| D | Total | | 533,505 |

<img src="../outputs/baseline/by_digit.png" width="85%">

Figure A1. Generated (left) and real (right) images, grouped by the digit the classifier reads, with the count out of 1,000.

<img src="../outputs/baseline/closest_pairs.png" width="85%">

Figure A2. The 8 most similar pairs among the generated (top) and the real (bottom) images, with their pixel distance.

<img src="../outputs/comparison/losses.png" width="85%">

Figure A3. Mean loss per epoch for the baseline and the convolutional GAN.

<img src="../outputs/cgan/samples/epoch_20.png" width="45%">

Figure A4. The conditional GAN after 20 epochs: row k holds ten images generated with the label k.

## References

1. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., and Bengio, Y. (2014). Generative Adversarial Nets. Advances in Neural Information Processing Systems 27.
2. Radford, A., Metz, L., and Chintala, S. (2016). Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks. International Conference on Learning Representations.
3. Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., and Chen, X. (2016). Improved Techniques for Training GANs. Advances in Neural Information Processing Systems 29.
4. Mirza, M., and Osindero, S. (2014). Conditional Generative Adversarial Nets. arXiv:1411.1784.
5. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., and Hochreiter, S. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. Advances in Neural Information Processing Systems 30.
6. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., and Courville, A. (2017). Improved Training of Wasserstein GANs. Advances in Neural Information Processing Systems 30.
7. LeCun, Y., Cortes, C., and Burges, C. J. C. (1998). The MNIST database of handwritten digits. http://yann.lecun.com/exdb/mnist/
8. Ioffe, S., and Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. International Conference on Machine Learning.
9. Kingma, D. P., and Ba, J. (2015). Adam: A Method for Stochastic Optimization. International Conference on Learning Representations.
10. PyTorch DCGAN tutorial, https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html

## Code sources

The training loop follows Algorithm 1 of Goodfellow et al. (2014), with the non-saturating generator loss. The optimizer settings and the convolutional design follow Radford et al. (2016) and the PyTorch DCGAN tutorial. The classifier score follows Salimans et al. (2016), and the conditional GAN follows Mirza and Osindero (2014). The data transform is the one given in the assignment. The README lists the same sources file by file.
