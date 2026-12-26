Dear Program Chairs Mauro Conti and Chunhua Su,

# Re: Revised submission of “DeepFinger: A Dynamic Fingerprinting Framework for Digital Rights Management in Model Distribution” (Paper ID: 4643)

Thank you for the conditional acceptance of our paper and for the reviewers’ careful and constructive comments. We have revised the manuscript substantially and provide our complete point-by-point response below. For clarity, each response is followed by a concise summary of the corresponding manuscript changes.


## RESPONSE TO REVIEWER #1

We thank the reviewer for recognizing the relevance of DeepFinger to digital watermarking, AI security, and digital rights management, as well as for acknowledging the breadth of the original evaluation. The comments helped us clarify the technical contribution, make the system assumptions operational, expand the evaluation, and narrow claims that were not sufficiently supported.

### Comment 1:

“The novelty over existing backdoor-based watermarking and fingerprinting methods is not fully convincing; the paper combines known ideas, but the new technical contribution should be more clearly distinguished from prior work.”

### Response:

We agree that the original manuscript did not clearly separate the technical foundation from our contribution. DeepFinger does not claim to introduce trigger optimization or backdoor watermarking. An ownership watermark establishes whether a suspicious model originates from an owner, whereas a model fingerprint must additionally distinguish the copies delivered to different recipients.

Existing representative fingerprinting methods prepare identifiers before a user request: DeepMarks relies on a preallocated finite codebook, and DeepDIST assigns pre-partitioned trigger subsets. DeepFinger instead generates a fingerprint after a user request is accepted and binds it to the user’s registration record and distributed model copy. We refer to this on-demand allocation and binding process as dynamic fingerprinting.

Technically, we optimize a trigger while keeping the source model fixed. The guidance loss relates the trigger to the user-provided guidance image, while the evasion loss suppresses the target-class response on an independently initialized reference model. Fingerprint fine-tuning then reinforces the latent natural-backdoor response in the distributed copy. In the ablation study, using only one of the two additional losses results in innocent-user WSRs above 97%. Combining both losses retains an owner WSR of 100% and reduces the innocent-user WSR to 7.62%±3.48% and 10.92%±4.07% for the two evaluated guidance-image types.

DeepFinger further organizes guidance-image registration, on-demand generation, copy binding, black-box verification, and colluder screening into a distribution workflow. The revised manuscript presents this framework-level contribution separately from the existing trigger-optimization foundation.

### Changes in the manuscript:

- We clarified the differences among ownership watermarking, conventional fingerprinting, and dynamic fingerprinting in the Introduction, Related Work, and Contributions.
- We revised the method section to explain the roles of guided trigger generation, the evasion loss, fingerprint fine-tuning, and the registration-to-tracing workflow.


### Comment 2:

“Several important assumptions are under-specified, especially the use of user-provided private guidance images, the legitimacy check, key management, and how similar or maliciously chosen guidance images are handled in practice.”

### Response:

We expanded the threat model to specify the system roles and trust boundary. The model owner controls fingerprint generation, embedding, verification, and the private registration records. A user may submit a valid image or attempt to submit a duplicate, near-duplicate, low-quality, or task-related image. We assume that an adversary cannot access other users’ private guidance images or the owner’s generation records. Complete compromise of the owner or registry is outside the scope of this work.

We now define a guidance image as a private fingerprint-registration input rather than a standalone cryptographic key. Registration checks are performed in sequence. The owner validates the image format and dimensions, uses Shannon entropy and Laplacian variance to identify low-information or severely blurred inputs, uses a cryptographic hash to detect exact duplicates, and uses VGG-feature cosine similarity to detect near-duplicates and images that are excessively close to the main-task reference set.

For an accepted request, the private registry records the user identity, image hash and feature, target label, generation parameters, random seed, and model-copy identifier. The protected guidance image and generation record are retained by the owner for fingerprint reconstruction and are not distributed with the model copy. The manuscript also states the need for encrypted storage, access control, and audit logging.

We added a CIFAR-10 validation covering valid external images, exact duplicates, near-duplicates, low-quality images, and task-related images. The four invalid input types are rejected at a rate of 100%, while the rejection rate for valid external images is 9.7%. For accepted valid images, the owner WSR is 100% and the cross-user WSR is 15.5%. These results characterize the evaluated registration rules and input constructions.

### Changes in the manuscript:

- We expanded the Threat Model and Section 5.1 to define guidance-image registration, record protection, and the trust boundary.
- We added the guidance-image legitimacy validation and its results in Section 6.2.


### Comment 3:

“The collusion evaluation is limited: the method works mainly for small-scale settings, and the paper itself shows unstable results for 3-user block-wise collusion. This weakens the claim of collusion resistance.”

### Response:

We agree that the original evidence did not support a broad collusion-resistance claim. We therefore expanded both evaluated collusion settings and revised the conclusions.

For parameter averaging, the revised evaluation covers groups ranging from 2 to 50 colluders. DeepFinger detects all colluders in the evaluated 2–3-user settings on FashionMNIST, CIFAR-10, and CIFAR-100. The detection rate decreases as the group grows, although some participants remain detectable in several larger-group settings.

For block-wise cut-and-paste, the revised evaluation covers 2–8 colluders. The upper bound is determined by the eight BasicBlocks in the evaluated ResNet-18 and the requirement that each colluder contribute at least one block. All colluders are detected in the evaluated 2-user setting, after which the detection rate decreases as the group size increases. This directly exposes, rather than obscures, the limitation observed in the original 3-user experiment.

We no longer describe DeepFinger as providing complete resistance to collusion. The revised conclusion is that it supports tracing in the evaluated small-scale settings and retains decreasing, partial tracing capability in some larger settings. DeepFinger is a passive forensic mechanism; sufficiently large groups or more complex nonlinear recombination may reduce fingerprints below the detection threshold.

### Changes in the manuscript:

- We expanded the parameter-averaging and block-wise collusion evaluations and report detection rate as a function of collusion size.
- We narrowed the collusion claims in the experimental discussion and limitations.


### Comment 4:

“The experiments are restricted to relatively standard image-classification benchmarks and modest architectures; more realistic model-distribution scenarios would make the claims much stronger.”

### Response:

We acknowledge this limitation. To provide evidence across a deeper and higher-capacity architecture, we added ResNet-50 experiments on CIFAR-10 and CIFAR-100 in addition to the original CNN and ResNet-18 experiments.

For ResNet-50, the accuracy of the fingerprinted model copies is 94.33%±0.37% on CIFAR-10, compared with a source-model baseline of 94.03%. On CIFAR-100, the corresponding values are 77.29%±0.61% and 77.55%. The owner WSR is 100% on both datasets, while the innocent-user WSR remains in the lower ranges reported in the revised table. The revision also reports the measured WSR trends under fine-tuning, pruning, and quantization for the evaluated architectures.

Adding ResNet-50 broadens the architecture evidence but does not constitute validation on arbitrary model families or an operational industry deployment. We therefore added concrete medical on-premise and industrial/OEM distribution scenarios to motivate the problem and revised the claims to refer specifically to the evaluated image-classification datasets, architectures, and attacks.

### Changes in the manuscript:

- We added the ResNet-50 evaluation on CIFAR-10 and CIFAR-100.
- We added concrete distribution scenarios and limited the claims throughout the manuscript to the evaluated settings.


### Comment 5:

“The verification thresholds also appear fixed without sufficient analysis of false positives/false negatives or ROC-style trade-offs.”

### Response:

We added the CIFAR-10 WSR statistics used to select the ownership-verification threshold. The target, fine-tuned, and extracted fingerprint models have WSRs of 100.00%, 96.20%±2.15%, and 86.29%±1.8%, respectively. The non-fingerprint model and other users’ fingerprints have WSRs of 5.73%±3.41% and 14.90%±6.52%, respectively.

Based on the empirical separation between the reported positive and negative cases, we set the evaluated ownership threshold to \(\tau_{\mathrm{own}}=70\%\). This threshold lies between the observed distributions in the current evaluation. We do not claim that it provides an exhaustive false-positive/false-negative characterization for all deployment distributions. A deployment involving different models, data, or query conditions should recalibrate the threshold using representative positive and negative cases.

### Changes in the manuscript:

- We added a Verification Threshold subsection with the WSR statistics and the basis for \(\tau_{\mathrm{own}}=70\%\).
- We clarified that the threshold is empirically selected for the evaluated setting.


### Comment 6:

“The comparison with existing methods is not always sufficiently quantitative, and some tables/figures are hard to interpret. The paper would benefit from clearer threat-model discussion, stronger baseline comparisons across all claimed properties, and a more careful treatment of practical deployment limitations.”

### Response:

We revised the presentation throughout the manuscript. Figure and table captions now identify the relevant metrics, model states, subfigures, and symbols without repeating the full discussion. We standardized terms such as guidance image, fingerprinted model copy, owner WSR, innocent-user WSR, and colluder detection rate. We also corrected grammatical issues and replaced unsupported expressions with statements limited to the measured settings.

For quantitative comparison, the model-extraction experiment compares DeepFinger with MBW and MEA using source- and surrogate-model accuracy and WSR on FashionMNIST, CIFAR-10, and CIFAR-100. For broader properties whose assumptions and evaluation protocols differ across methods, the comparison table is retained as a capability-level summary and its symbols are explicitly defined as demonstrated support, limited support, and no reported support. We avoid presenting these non-uniform results as a direct quantitative ranking.

The revised threat model identifies the trusted owner, registered users, malicious submissions, model-modification adversaries, and colluders, and states that complete owner or registry compromise is outside scope. The revised motivation distinguishes copy association from proof of malicious intent, while the experimental discussion limits the evidence to the evaluated settings and identifies large-scale or nonlinear collusion as a remaining limitation.

### Changes in the manuscript:

- We revised the threat model, figure and table explanations, terminology, and comparison presentation.
- We added an explicit discussion of deployment assumptions and limitations.


## RESPONSE TO REVIEWER #2

We thank the reviewer for the positive assessment of the image-guided fingerprinting design and for identifying areas where the application motivation, guidance-image space, and tracing procedure required further support.

### Comment 1:

“The paper assumes that distributed copies of discriminative models need recipient-level traceability, but this setting is not very well motivated. For the image classification models used in the experiments, the paper should explain more concretely what disputes user-level tracing would resolve beyond ordinary ownership watermarking.”

### Response:

We added two concrete distribution scenarios. A medical-image classifier may need to be delivered to several hospitals for privacy-preserving on-premise deployment, and an industrial inspection model may be licensed to different manufacturers or OEM partners. In both cases, model parameters are delivered to multiple independent recipients.

If a copy later appears in a public repository, a competing product, or an unauthorized deployment, an ownership watermark can establish its origin but cannot determine which authorized delivery is associated with the leaked copy. A recipient-specific fingerprint binds each distributed copy to its user and registration record, thereby supporting license auditing and leakage investigation.

We also clarify the evidentiary scope: the fingerprint associates a suspicious model with a distributed copy or recipient, but it does not by itself prove malicious intent because leakage may also result from account compromise or system intrusion.

### Changes in the manuscript:

- We added the multi-hospital and industrial/OEM distribution scenarios to the Introduction and distinguished ownership verification from recipient-level tracing.


### Comment 2:

“Table 2 only covers a few guidance image types. Since images are used as keys, the paper should test cases such as similar images, low-quality images, and duplicate or near-duplicate submissions.”

### Response:

We revised the terminology to define the guidance image as a private registration input rather than a standalone cryptographic key, and we made the legitimacy check operational. Low-information and blurred images are screened using Shannon entropy and Laplacian variance. Exact duplicates are detected using file hashes. Near-duplicates and task-related images are detected using VGG-feature cosine similarity against the registered guidance set and a main-task reference set, respectively.

The thresholds are selected on a calibration set disjoint from the evaluation inputs and then fixed at \(\tau_{\mathrm{ent}}=4.0\) bits, \(\tau_{\mathrm{blur}}=60\), \(\tau_{\mathrm{dup}}=0.95\), and \(\tau_{\mathrm{task}}=0.90\). The new CIFAR-10 experiment covers valid external images, exact duplicates, transformed near-duplicates, low-quality inputs, and task-related images. Exact duplicates, near-duplicates, low-quality images, and task-related images are rejected at a rate of 100%; valid external images have a rejection rate of 9.7%. For the accepted valid images, the owner WSR is 100% and the cross-user WSR is 15.5%.

These results validate the specified rules under the evaluated constructions. We do not interpret them as proving completeness over arbitrary image spaces or cryptographic security of the guidance image.

### Changes in the manuscript:

- We specified the guidance-image checks and thresholds in Section 5.1 and added the corresponding validation in Section 6.2.


### Comment 3:

“The colluder detection procedure, especially the coarse screening step, also needs more operational detail.”

### Response:

We now define the two-stage procedure explicitly. Before distribution, the owner privately stores a fixed coarse-screening set of ten clean images that are not used for fingerprint embedding. For every registered user, the owner reconstructs the user’s trigger from the private registration record, applies it to these ten images, queries the suspicious model, and computes a screening WSR. Users whose score reaches the predefined screening threshold form the candidate set \(\mathcal{C}\). The raw guidance images are never submitted to the suspicious model.

Only users in \(\mathcal{C}\) undergo full verification. For each candidate, the owner uses an additional set of \(m\) clean images, disjoint from the screening set, to construct the full trigger set. A candidate is identified as a colluder when the resulting WSR reaches \(\tau_{\mathrm{col}}=50\%\). For \(n\) registered users, the two stages require \(10n+m|\mathcal{C}|\) queries, compared with \(mn\) queries if every user undergoes full verification.

This revision provides the operational procedure and query-complexity analysis. We do not claim a separate experimental validation of the coarse-screening stage beyond the tracing experiments reported in the paper.

### Changes in the manuscript:

- We expanded Section 5.4 to define the screening set, candidate rule, full verification, privacy treatment, and query complexity.


## RESPONSE TO REVIEWER #3

We sincerely thank the reviewer for the positive assessment of the importance and novelty of DeepFinger and for recommending acceptance. No specific revision was requested. In response to the concerns raised by the other reviewers, we have nevertheless clarified the contribution, expanded the evaluation, strengthened the threat model and registration procedure, and narrowed the conclusions to the evidence provided by the evaluated settings.


We thank the Program Chairs and all reviewers again for their time and constructive feedback. We believe that the revised manuscript is clearer, more reproducible, and more appropriately scoped. We hope that the revisions and responses satisfactorily address all concerns, and we look forward to the final decision.

Sincerely,

Linqi Li, Wei Wu, Youyang Qu, Cong Zuo, Lei Xu, and Jianghua Liu
On behalf of all authors
