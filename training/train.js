// Use pure TFJS with CPU backend (default if no other backend registered)
require('@tensorflow/tfjs');
const tf = require('@tensorflow/tfjs');
const fs = require('fs');
const path = require('path');
const { Jimp } = require('jimp');

const DATA_DIR = './images';
const MODEL_DIR = './model';
const IMG_SIZE = 300;
const EPOCHS = 5; // Reduced for testing
const BATCH_SIZE = 32;

async function loadData() {
    console.log('Loading images...');
    const categories = fs.readdirSync(DATA_DIR).filter(f => !f.startsWith('.') && fs.statSync(path.join(DATA_DIR, f)).isDirectory());

    // Sort directories to ensure consistent label mapping
    categories.sort((a, b) => parseInt(a) - parseInt(b));

    const numericLabels = categories.map(c => parseInt(c));
    const numClasses = numericLabels[numericLabels.length - 1] + 1;

    console.log(`Found ${categories.length} categories. Max label: ${numClasses - 1}`);

    // Collect all file paths first
    const items = [];
    for (const labelDir of categories) {
        const dirPath = path.join(DATA_DIR, labelDir);
        const files = fs.readdirSync(dirPath).filter(f => f.endsWith('.png'));
        const label = parseInt(labelDir);
        for (const file of files) {
            items.push({ path: path.join(dirPath, file), label });
        }
    }

    tf.util.shuffle(items);

    const images = [];
    const labels = [];

    console.log(`Processing ${items.length} images...`);

    for (let i = 0; i < items.length; i++) {
        const item = items[i];
        try {
            const image = await Jimp.read(item.path);
            // image.resize(IMG_SIZE, IMG_SIZE); // data is already 300x300
            // image.grayscale(); // This modifies image in place

            const p = [];

            image.scan(0, 0, image.bitmap.width, image.bitmap.height, (x, y, idx) => {
                // Since grayscale, R=G=B. Just take R.
                // Normalize 0-255 -> 0-1
                const pixel = image.bitmap.data[idx] / 255.0;
                p.push(pixel);
            });

            const tensor = tf.tensor3d(p, [IMG_SIZE, IMG_SIZE, 1]);

            images.push(tensor);
            labels.push(item.label);

            if ((i + 1) % 50 === 0) {
                console.log(`Loaded ${i + 1}/${items.length} images...`);
                // tf.nextFrame(); // Not needed in Node usually, but helps strict implementations
            }

        } catch (e) {
            console.error(`Error loading ${item.path}:`, e);
        }
    }

    console.log(`Loaded ${images.length} samples.`);

    // Stack tensors
    const xs = tf.stack(images);
    const ys = tf.oneHot(tf.tensor1d(labels, 'int32'), numClasses);

    // Dispose individual tensors after stacking? No, stack creates copy?
    // tf.stack creates NEW tensor. Input tensors are distinct.
    // So distinct ones should be disposed to save memory IF stack copies.
    // Yes, stack copies.
    images.forEach(t => t.dispose());

    return { xs, ys, numClasses };
}

async function train() {
    const { xs, ys, numClasses } = await loadData();

    console.log(`Training with shape: ${xs.shape} -> ${ys.shape}`);

    const model = tf.sequential();

    // Simple CNN
    model.add(tf.layers.conv2d({
        inputShape: [IMG_SIZE, IMG_SIZE, 1],
        filters: 16,
        kernelSize: 3,
        activation: 'relu'
    }));
    model.add(tf.layers.maxPooling2d({ poolSize: [2, 2] }));

    model.add(tf.layers.conv2d({
        filters: 32,
        kernelSize: 3,
        activation: 'relu'
    }));
    model.add(tf.layers.maxPooling2d({ poolSize: [2, 2] }));

    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    model.add(tf.layers.dropout({ rate: 0.5 }));
    model.add(tf.layers.dense({ units: numClasses, activation: 'softmax' }));

    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });

    await model.fit(xs, ys, {
        epochs: EPOCHS,
        batchSize: BATCH_SIZE,
        validationSplit: 0.2,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                console.log(`Epoch ${epoch + 1}: loss=${logs.loss.toFixed(4)}, acc=${logs.acc.toFixed(4)}, val_loss=${logs.val_loss?.toFixed(4)}, val_acc=${logs.val_acc?.toFixed(4)}`);
            }
        }
    });

    console.log("Training complete.");

    if (!fs.existsSync(MODEL_DIR)) {
        fs.mkdirSync(MODEL_DIR);
    }

    // Custom save handler
    const saveHandler = tf.io.withSaveHandler(async (artifacts) => {
        // artifacts has modelTopology and weightSpecs and weightData (ArrayBuffer)
        const modelJSON = {
            modelTopology: artifacts.modelTopology,
            format: artifacts.format,
            generatedBy: artifacts.generatedBy,
            convertedBy: artifacts.convertedBy,
            weightsManifest: [{
                paths: ['./weights.bin'],
                weights: artifacts.weightSpecs
            }]
        };

        fs.writeFileSync(path.join(MODEL_DIR, 'model.json'), JSON.stringify(modelJSON));
        fs.writeFileSync(path.join(MODEL_DIR, 'weights.bin'), Buffer.from(artifacts.weightData));

        console.log("Written model.json and weights.bin");
        return {
            modelArtifactsInfo: {
                dateSaved: new Date(),
                modelTopologyType: 'JSON',
                weightDataBytes: artifacts.weightData.byteLength
            }
        };
    });

    await model.save(saveHandler);
    console.log(`Model saved to ${MODEL_DIR}`);
}

train();
