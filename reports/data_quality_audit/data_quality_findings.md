# RADAR Data Quality Audit

## Dataset summaries

### dataset-drift-engineered.csv

- Rows: 484,753
- Columns: 23
- Exact duplicate rows: 448,979
- Feature duplicate rows: 457,966
- Conflicting label rows: 135,145

#### Target distributions

**target-class**

- 0: 250,011
- 1: 234,742

**target**

- goodware: 250,011
- Lynx: 26,125
- Akira: 39,075
- BlackBasta: 28,106
- LockBit: 41,395
- Meow: 22,820
- CyberVolk: 31,396
- Medusa: 45,825

#### Findings

- numeric_conversion_failures: target (484753)

---

### dataset-drift-fasttext.csv

- Rows: 484,753
- Columns: 50
- Exact duplicate rows: 14,370
- Feature duplicate rows: 14,370
- Conflicting label rows: 0

#### Target distributions

**target-class-name**

- goodware: 250,011
- Lynx: 26,125
- Akira: 39,075
- BlackBasta: 28,106
- LockBit: 41,395
- Meow: 22,820
- CyberVolk: 31,396
- Medusa: 45,825

**target-class**

- 0: 250,011
- 1: 234,742

#### Findings

- numeric_conversion_failures: @timestamp (484753)
- numeric_conversion_failures: target-class-name (484753)

---

### dataset-drift-all.csv

- Rows: 484,753
- Columns: 71
- Exact duplicate rows: 14,006
- Feature duplicate rows: 14,006
- Conflicting label rows: 0

#### Target distributions

**target-class-name**

- goodware: 250,011
- Lynx: 26,125
- Akira: 39,075
- BlackBasta: 28,106
- LockBit: 41,395
- Meow: 22,820
- CyberVolk: 31,396
- Medusa: 45,825

**target-class**

- 0: 250,011
- 1: 234,742

#### Findings

- numeric_conversion_failures: @timestamp (484753)
- numeric_conversion_failures: target-class-name (484753)

---

### dataset-imbalanced-5-engineered.csv

- Rows: 333,420
- Columns: 23
- Exact duplicate rows: 292,051
- Feature duplicate rows: 295,363
- Conflicting label rows: 12,024

#### Target distributions

**target-class**

- 0: 318,204
- 1: 15,216

**target-class-name**

- goodware: 318,204
- Medusa-26af2222204fca27c0fdabf9eefbfdb638a8a9322b297119f85cce3c708090f0: 2,500
- Akira-87b4020bcd3fad1f5711e6801ca269ef5852256eeaf350f4dde2dc46c576262d: 595
- Akira-9fd1338920e1e43932073399d021ef0cebfeb140100dd6f13b9143b37093131d: 583
- LockBit-3c4fb5a1a8cdc44675df9d61c55a83b6f017a84cb01b06053b8f3953f9794d90: 703
- BlackBasta-723d1cf3d74fb3ce95a77ed9dff257a78c8af8e67a82963230dd073781074224: 554
- Lynx-b378b7ef0f906358eec595777a50f9bb5cc7bb6635e0f031d65b818a26bdc4ee: 373
- LockBit-b65b65c3ccf923af7be7db31b3919120e47849cc3e870afdac1bc555fc25b200: 1,471
- BlackBasta-3d8713641264c41cd6784c5569c1447299fba88633070e40e70bb3ae2b4c5a4e: 579
- LockBit-438f5a1fb09af237ae99326f03cf8af16d8c7f03d5a787948aea4f98d6b594cd: 246
- LockBit-5f227a96e12db3cb3d4f39028e7ee99526e7704301e25bb77fedf478a99f2739: 265
- CyberVolk-102276ae1f518745695fe8f291bf6e69856b91723244881561bb1a2338d54b12: 2,079
- Akira-1ec34305e593c27bb95d538d45b6a17433e71fa1c1877ce78bf2dbda6839f218: 1,083
- Meow-435a917a2ad1adbe35e97247d7c2dc0d50be12b2d1a311d5b2a7b28dd315fc33: 225
- CyberVolk-4331d2c1d7e3b285c951be6ab77984072044cb0085e71b448d6858c421826bc8: 189
- BlackBasta-7883f01096db9bcf090c2317749b6873036c27ba92451b212b8645770e1f0b8a: 2,790
- Lynx-85699c7180ad77f2ede0b15862bb7b51ad9df0478ed394866ac7fa9362bf5683: 293
- Akira-8a2d54e3230a4e7656ca760b512a879e0cacbe912a519a1be6916449bd6b5628: 688

#### Findings

- numeric_conversion_failures: target-class-name (333420)

---

### dataset-imbalanced-5-fasttext.csv

- Rows: 333,420
- Columns: 50
- Exact duplicate rows: 19,797
- Feature duplicate rows: 19,799
- Conflicting label rows: 2

#### Target distributions

**target-class-name**

- goodware: 318,204
- Medusa-26af2222204fca27c0fdabf9eefbfdb638a8a9322b297119f85cce3c708090f0: 2,500
- Akira-87b4020bcd3fad1f5711e6801ca269ef5852256eeaf350f4dde2dc46c576262d: 595
- Akira-9fd1338920e1e43932073399d021ef0cebfeb140100dd6f13b9143b37093131d: 583
- LockBit-3c4fb5a1a8cdc44675df9d61c55a83b6f017a84cb01b06053b8f3953f9794d90: 703
- BlackBasta-723d1cf3d74fb3ce95a77ed9dff257a78c8af8e67a82963230dd073781074224: 554
- Lynx-b378b7ef0f906358eec595777a50f9bb5cc7bb6635e0f031d65b818a26bdc4ee: 373
- LockBit-b65b65c3ccf923af7be7db31b3919120e47849cc3e870afdac1bc555fc25b200: 1,471
- BlackBasta-3d8713641264c41cd6784c5569c1447299fba88633070e40e70bb3ae2b4c5a4e: 579
- LockBit-438f5a1fb09af237ae99326f03cf8af16d8c7f03d5a787948aea4f98d6b594cd: 246
- LockBit-5f227a96e12db3cb3d4f39028e7ee99526e7704301e25bb77fedf478a99f2739: 265
- CyberVolk-102276ae1f518745695fe8f291bf6e69856b91723244881561bb1a2338d54b12: 2,079
- Akira-1ec34305e593c27bb95d538d45b6a17433e71fa1c1877ce78bf2dbda6839f218: 1,083
- Meow-435a917a2ad1adbe35e97247d7c2dc0d50be12b2d1a311d5b2a7b28dd315fc33: 225
- CyberVolk-4331d2c1d7e3b285c951be6ab77984072044cb0085e71b448d6858c421826bc8: 189
- BlackBasta-7883f01096db9bcf090c2317749b6873036c27ba92451b212b8645770e1f0b8a: 2,790
- Lynx-85699c7180ad77f2ede0b15862bb7b51ad9df0478ed394866ac7fa9362bf5683: 293
- Akira-8a2d54e3230a4e7656ca760b512a879e0cacbe912a519a1be6916449bd6b5628: 688

**target-class**

- 0: 318,204
- 1: 15,216

#### Findings

- numeric_conversion_failures: @timestamp (333420)
- numeric_conversion_failures: target-class-name (333420)

---

### dataset-imbalanced-10-engineered.csv

- Rows: 350,604
- Columns: 23
- Exact duplicate rows: 303,527
- Feature duplicate rows: 311,402
- Conflicting label rows: 31,909

#### Target distributions

**target-class**

- 0: 318,204
- 1: 32,400

**target-class-name**

- goodware: 318,204
- CyberVolk-48630e76e438952a2030f1db408993e088839a801243b5d42e559afda4189f33: 2,886
- BlackBasta-7883f01096db9bcf090c2317749b6873036c27ba92451b212b8645770e1f0b8a: 2,790
- Lynx-d5ca3e0e25d768769e4afda209aca1f563768dae79571a38e3070428f8adf031: 2,457
- Akira-566ef5484da0a93c87dd0cb0a950a7cff4ab013175289cd5fccf9dd7ea430739: 3,866
- Medusa-8e797fff8fae9afb216b81ae341aac9f05f419061075b0f6ce4c0c7a67f458a4: 1,370
- Akira-1ec34305e593c27bb95d538d45b6a17433e71fa1c1877ce78bf2dbda6839f218: 1,083
- LockBit-3c4fb5a1a8cdc44675df9d61c55a83b6f017a84cb01b06053b8f3953f9794d90: 703
- Lynx-b378b7ef0f906358eec595777a50f9bb5cc7bb6635e0f031d65b818a26bdc4ee: 373
- LockBit-5f227a96e12db3cb3d4f39028e7ee99526e7704301e25bb77fedf478a99f2739: 265
- Meow-222e2b91f5becea8c7c05883e4a58796a1f68628fbb0852b533fed08d8e9b853: 4,474
- BlackBasta-723d1cf3d74fb3ce95a77ed9dff257a78c8af8e67a82963230dd073781074224: 554
- BlackBasta-9bbe6414ce22cb5e19f294004cb5cdbc883479d99629ddcdb5b70e9806306e42: 1,428
- CyberVolk-e26db13a9660555448acb7591f382b480b0252d19e3ad6c6678ba5e1f03d6458: 604
- Medusa-b2493a580153291b69ca23190d00a00b1220cd0aadf469b3974fdaa726516649: 1,419
- Medusa-ba87d97a4c7dec4e2eef997190f5f875c8564395bf3c95bd95055f447c495387: 1,139
- LockBit-315d043b99f988ce9d9f69d7225292eb44623a97c1a029933b62ede699fa9f13: 2,596
- BlackBasta-882019d1024778e13841db975d5e60aaae1482fcf86ba669e819a68ce980d7d3: 2,196
- Akira-4102ee321317c71841798078072a6c13b6a4890bbee7aa9c31f6ac7d0d4afaef: 1,658
- Lynx-85699c7180ad77f2ede0b15862bb7b51ad9df0478ed394866ac7fa9362bf5683: 293
- LockBit-438f5a1fb09af237ae99326f03cf8af16d8c7f03d5a787948aea4f98d6b594cd: 246

#### Findings

- numeric_conversion_failures: target-class-name (350604)

---

### dataset-imbalanced-10-fasttext.csv

- Rows: 350,604
- Columns: 50
- Exact duplicate rows: 19,908
- Feature duplicate rows: 19,918
- Conflicting label rows: 16

#### Target distributions

**target-class-name**

- goodware: 318,204
- CyberVolk-48630e76e438952a2030f1db408993e088839a801243b5d42e559afda4189f33: 2,886
- BlackBasta-7883f01096db9bcf090c2317749b6873036c27ba92451b212b8645770e1f0b8a: 2,790
- Lynx-d5ca3e0e25d768769e4afda209aca1f563768dae79571a38e3070428f8adf031: 2,457
- Akira-566ef5484da0a93c87dd0cb0a950a7cff4ab013175289cd5fccf9dd7ea430739: 3,866
- Medusa-8e797fff8fae9afb216b81ae341aac9f05f419061075b0f6ce4c0c7a67f458a4: 1,370
- Akira-1ec34305e593c27bb95d538d45b6a17433e71fa1c1877ce78bf2dbda6839f218: 1,083
- LockBit-3c4fb5a1a8cdc44675df9d61c55a83b6f017a84cb01b06053b8f3953f9794d90: 703
- Lynx-b378b7ef0f906358eec595777a50f9bb5cc7bb6635e0f031d65b818a26bdc4ee: 373
- LockBit-5f227a96e12db3cb3d4f39028e7ee99526e7704301e25bb77fedf478a99f2739: 265
- Meow-222e2b91f5becea8c7c05883e4a58796a1f68628fbb0852b533fed08d8e9b853: 4,474
- BlackBasta-723d1cf3d74fb3ce95a77ed9dff257a78c8af8e67a82963230dd073781074224: 554
- BlackBasta-9bbe6414ce22cb5e19f294004cb5cdbc883479d99629ddcdb5b70e9806306e42: 1,428
- CyberVolk-e26db13a9660555448acb7591f382b480b0252d19e3ad6c6678ba5e1f03d6458: 604
- Medusa-b2493a580153291b69ca23190d00a00b1220cd0aadf469b3974fdaa726516649: 1,419
- Medusa-ba87d97a4c7dec4e2eef997190f5f875c8564395bf3c95bd95055f447c495387: 1,139
- LockBit-315d043b99f988ce9d9f69d7225292eb44623a97c1a029933b62ede699fa9f13: 2,596
- BlackBasta-882019d1024778e13841db975d5e60aaae1482fcf86ba669e819a68ce980d7d3: 2,196
- Akira-4102ee321317c71841798078072a6c13b6a4890bbee7aa9c31f6ac7d0d4afaef: 1,658
- Lynx-85699c7180ad77f2ede0b15862bb7b51ad9df0478ed394866ac7fa9362bf5683: 293
- LockBit-438f5a1fb09af237ae99326f03cf8af16d8c7f03d5a787948aea4f98d6b594cd: 246

**target-class**

- 0: 318,204
- 1: 32,400

#### Findings

- numeric_conversion_failures: @timestamp (350604)
- numeric_conversion_failures: target-class-name (350604)

---

