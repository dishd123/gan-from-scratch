# Generative Adversarial Networks on MNIST

Disha Deshmukh. CS667 Machine Learning, Fall 2026.


The code is in the submitted zip and in the GitHub repository `https://github.com/dishd123/gan-from-scratch`. 

`bash run_all.sh` run the code end-to-end and rebuilds every result in this report.https://github.com/dishd123/gan-from-scratch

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

| Setting | Value | Reason / source |
| --- | --- | --- |
| Learning rate, both networks | 0.0002 | Provided value; not tuned here. DCGAN used this Adam learning rate and found 0.001 too high |
| Adam beta1 | 0.5 | Provided value; not tuned here. DCGAN reported that the default 0.9 made training oscillate |
| Batch size | 128 | Provided value; gives 469 updates per epoch |
| Epochs | 20 | Suggested run length; most of the 64 samples were readable digits by epoch 5, and training took 57 seconds |
| Latent size | 100 | Provided value; not tuned here |
| Loss | Binary cross-entropy | Specified by the assignment |
| Random seed | 0 | Fixes the starting weights, the noise and the batch order |

I did not tune the given settings. The learning rate, beta1, batch size and latent size match those used in DCGAN (Radford et al., 2016); I kept them the same for the convolutional run so the comparison would not also change the training settings.

Reproducibility. Seed 0 fixes training and the classifier of section 6, seed 1 the 1,000 evaluation images, and seed 7 the ten images of section 10. I removed the generated outputs and ran `bash run_all.sh` again. The images and evaluation numbers matched; only the recorded training times changed.

## 4. Loss curves

<img src="../outputs/baseline/losses.png" width="70%">

Figure 1. Baseline training curves. Left: the loss of each batch (faint) and of each epoch (dots). The dotted lines are the balance values, 1.386 for D and 0.693 for G. Right: D's mean output on real images, D(x), and on generated images, D(G(z)).

The batch losses jump around most in the first few epochs, especially the generator's, but neither epoch mean runs away. The discriminator mean settles around 1.2–1.3, a little below the 1.386 balance line, while the generator mean falls to about 0.87, above the 0.693 line. Individual generator batches range from roughly 0.2 to 2.9 early on; discriminator batches are mostly around 0.8–1.7. D(x) declines from about 0.62 to 0.54, while D(G(z)) moves around 0.42–0.49 and ends near 0.47. Both outputs stay near 0.5, although D still scores real images somewhat higher. The losses look reasonably stable, but they do not tell the whole story: Figure 2 shows how readable the generated digits are.

## 5. Generated-image results

<img src="../outputs/baseline/progress.png" width="100%">

Figure 2. The same 64 noise vectors after epochs 1, 5, 10, 15 and 20.

<img src="../outputs/baseline/final_64.png" width="38%">

Figure 3. 64 images generated from new noise after the last epoch.

In Figure 2, the epoch 1 samples are mostly noise; recognizable digits start to appear by epoch 5 and become clearer in the later snapshots. In Figure 3, about 50 of the 64 images are easy to read as digits. The 1s and 7s are among the clearest, while 6s and 8s are less consistent in shape. All ten digits appear, and some are repeated. Strokes can still be fuzzy or broken, with stray white specks and merged, blob-like loops.

## 6. Training stability and diversity

Stability. The losses stay bounded, so training looks reasonably stable, even though the epoch means do not reach the balance values. The samples in Figure 2 get more legible across the five snapshots (epochs 1, 5, 10, 15 and 20).

To label generated images, I trained a small convolutional classifier on real MNIST. It has two 3 x 3 convolution layers with 32 and 64 filters, each followed by max pooling, and two Linear layers; it trained for 3 epochs with Adam at learning rate 0.001. It is 98.8% accurate on the 10,000 test images. I compared 1,000 generated images with the first 1,000 MNIST test images.

Table 3. Quality and diversity of the baseline, from outputs/baseline/metrics.json.

| Number | Generated | Real MNIST |
| --- | --- | --- |
| Classifier score (1 to 10) | 7.4 | 9.43 |
| Mean classifier confidence | 0.899 | 0.983 |
| Mean nearest-neighbour distance | 10.15 | 10.9 |
| Pairs closer than the closest real pair | 0 | - |
| Rarest digit (count of 1,000) | 5 (count=73) | 5 (count=87) |
| Commonest digit (count of 1,000) | 3 (count=151) | 1 (count=124) |

<img src="../outputs/baseline/class_distribution.png" width="50%">

Figure 4. Digit mix of the 1,000 generated and the 1,000 real images. An even mix is 10% each.

The classifier score is the Inception Score (Salimans et al., 2016), computed with my classifier in place of the Inception network. It is the exponential of the mean Kullback-Leibler (KL) divergence between each image's predicted digit probabilities and the digit mix of the whole set. It runs from 1 to 10. It is high only when the classifier is sure of each image's digit and all ten digits are equally common. The nearest-neighbour distance is the mean pixel distance from each image to the most similar other image in its set. MNIST is not evenly mixed: 11.2% of its training images are 1s and 9.0% are 5s, so a digit's expected count in 1,000 images runs from 90 to 112. By chance alone, one of the ten counts lands 19 or more from its expected value in about one run in three, and 27 or more in fewer than one run in twenty.

All ten digits appear, but the mix is uneven. The most common are 3s (151 generated, 105 real, against roughly 100 expected), about 51 above expectation and beyond the 27-count marker; the rarest are 5s (73 generated, 87 real, against about 90 expected), 17 below expectation and within that marker. In Figure A1, the generated digits are mostly recognizable but rougher and more speckled than the real examples; their lower confidence (0.899 versus 0.983) and classifier score (7.4 versus 9.43) reflect that difference. The generated images have a slightly smaller mean nearest-neighbour distance than the real set (10.15 versus 10.9), but none of their pairs is closer than the closest real pair. Figure A2 shows that the closest generated pairs are all 1s, with very similar strokes; one pair also has a stray speck in the same place. I do not see full mode collapse: all ten classes appear and there are no near-copies by this measure, although the uneven counts and similar-looking 1s show that variety is not perfect.

## 7. Additional experiment: convolutional layers

Change: I replaced the fully connected layers of both networks with DCGAN-style convolutional layers (Radford et al., 2016). G maps the noise through a Linear layer to 256 feature maps of 7 x 7. Two transposed convolutions with stride 2 grow them to 14 x 14 and then 28 x 28. A 3 x 3 convolution with Tanh then gives the image. G has 1,948,545 parameters, against 1,489,936 in the baseline G. D's two convolutions with stride 2 and LeakyReLU shrink the image from 28 x 28 to 14 x 14 to 7 x 7. A Linear layer and a Sigmoid follow; D has 138,561 parameters. As in the baseline, only G uses BatchNorm. DCGAN also uses it in D. I left it out, so that D differs from the baseline D only in its layers and their starting weights. Both networks use DCGAN's weight initialization, a normal distribution with standard deviation 0.02. Every setting in Table 2 stayed the same.

Reason. A fully connected layer treats the pixels as an unordered list, so it has to learn each stroke at each position separately. A convolution reuses one small filter at every position and always sees neighbouring pixels together, which suits the local strokes of a digit. I expected cleaner strokes and fewer stray specks.

Comparison. Table 4 compares the two runs, with the real images as the reference.

Table 4. Baseline against the convolutional GAN, from outputs/comparison/metrics.md.

| Metric | baseline | conv | real MNIST |
|---|---|---|---|
| Classifier score (1 to 10) | 7.4 | 7.7 | 9.43 |
| Mean classifier confidence | 0.899 | 0.905 | 0.983 |
| Mean nearest-neighbour distance | 10.15 | 11.83 | 10.9 |
| Pairs closer than the closest real pair | 0 | 0 | - |
| Rarest digit (count of 1,000) | 5 (73) | 2 (61) | 0 (86) |
| Commonest digit (count of 1,000) | 3 (151) | 6 (127) | 1 (124) |
| Training time (seconds) | 57 | 652 | - |


<img src="../outputs/comparison/samples.png" width="55%">

Figure 5. Last-epoch samples from the same fixed noise: baseline (left) and convolutional (right).

Figure 5 shows the same noise side by side, and the per-digit grids (Figures A1 and A5) show the difference across classes: the convolutional samples have cleaner, more connected strokes and fewer background specks, though some shapes are still distorted. Its classifier score rises from 7.4 to 7.7 and confidence from 0.899 to 0.905. The rarest and commonest convolutional counts are 61 twos and 127 sixes, compared with 73 fives and 151 threes for the baseline. In Figure A3, the convolutional losses stay nearly flat (D around 1.34–1.37 and G around 0.70–0.77), while the baseline D loss rises and G loss falls over training. The convolutional run took 652 seconds, compared with 57 seconds for the baseline.

Conclusion. The convolutional samples have the cleaner strokes and fewer specks I expected, and the classifier score and confidence improved slightly (7.4 to 7.7 and 0.899 to 0.905). I cannot say how much of that gain came from convolution itself, since the layers and initialization changed together. For these modest gains, I do not think the extra time—from 57 to 652 seconds—is worthwhile.

## 8. Limitations and possible improvements

- Each design was trained once, with one seed. By chance alone, one of the ten digit counts moves 19 or more from its expected value in about one run in three. The classifier score also changes between seeds, so a small difference between the two runs may not repeat. Training 3 to 5 seeds and reporting the spread would settle it.
- Every quality and diversity number depends on my classifier. It is 98.8% accurate on real test digits. It must also put every image, even a malformed one, into one of the ten classes.
- Pixel distance catches near-copies, but it treats a shift of one pixel as a large change. It therefore misses two images of the same style drawn a little apart.
- I did not compute the standard GAN metric, the Fréchet Inception Distance (Heusel et al., 2017), which compares feature statistics from a large pretrained network.
- The experiment changed the layers and their initialization together, so it measures the DCGAN-style design as a whole, not convolution alone.
- 20 epochs is short. The next things to try are longer training, one-sided label smoothing (Salimans et al., 2016), and the Wasserstein loss with gradient penalty (Gulrajani et al., 2017).

## 9. Conclusion

I built a fully connected MNIST GAN, compared it with a DCGAN-style version, and added a conditional GAN that draws a requested digit. The baseline's classifier score was 7.4 and its mean confidence was 0.899, compared with 9.43 and 0.983 for real images. All ten digits appeared, and no generated pair was closer than the closest real pair, though the class counts were uneven. The convolutional run raised the score to 7.7 and confidence to 0.905, but took 652 seconds instead of 57. The loss curves were useful for following training, but they did not show whether the digits looked right or whether there was enough variety. I had to check the generated images and the classifier results for that.

## 10. Bonus: conditional GAN

The conditional GAN (Mirza and Osindero, 2014) gives both networks the digit label. The label is a one-hot vector of 10 numbers. It is appended to the noise for G, which makes 110 inputs, and to the flattened image for D, which makes 794. The layers are otherwise the baseline's. Real images are paired with their true labels, and fake images with the label G was asked for. G can then fool D only by drawing the requested digit. Training used the baseline's settings. Figure A4 in the appendix shows ten images for every digit.

<img src="../outputs/cgan/ten_7s.png" width="80%">

Figure 6. Ten images generated with the label 7, each from new noise.

The classifier reads 95.5% of the 1,000 requested digits as the requested digit; digits 8 and 9 have the lowest share (89%), while 0, 1, 6 and 7 tie for the highest (100%). In Figure 6, 9 of the 10 images are read as 7s; they vary in slant, stroke thickness and overall style, though most have a clear angled top stroke.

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

<img src="../outputs/conv/by_digit.png" width="85%">

Figure A5. Convolutional GAN samples (left) and real MNIST images (right), grouped by the digit the classifier reads, with the count out of 1,000.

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
