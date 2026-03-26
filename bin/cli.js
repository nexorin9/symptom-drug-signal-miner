#!/usr/bin/env node

/**
 * Node.js CLI wrapper for symptom-drug-signal-miner
 */

const { execSync } = require('child_process');
const path = require('path');
const chalk = require('chalk');

// Get the directory where this script is located
const BIN_DIR = path.dirname(__filename);
// Project root is the parent of bin
const PROJECT_ROOT = path.dirname(BIN_DIR);

// Default Python executable
const PYTHON_CMD = process.platform === 'win32' ? 'python' : 'python3';

/**
 * Run a Python command synchronously
 */
function runPython(args, verbose = false) {
    const fullCommand = `${PYTHON_CMD} -u ${args.join(' ')}`;

    if (verbose) {
        console.log(chalk.gray(`Running: ${fullCommand}`));
    }

    try {
        execSync(fullCommand, {
            cwd: PROJECT_ROOT,
            stdio: 'inherit',
            env: { ...process.env }
        });
        return 0;
    } catch (e) {
        return e.status || -1;
    }
}

// Print header
console.log(chalk.cyan('症状-药物信号挖掘系统 v1.0.0\n'));

// Parse command
const args = process.argv.slice(2);
const command = args[0];

if (!command) {
    console.log('用法: sdsm <command> [options]');
    console.log('');
    console.log('命令:');
    console.log('  extract  提取症状和因果关系');
    console.log('  detect   运行统计信号检测');
    console.log('  report   生成信号报告');
    console.log('  all      运行完整流程');
    console.log('');
    console.log('使用示例:');
    console.log('  sdsm all --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --output-graph');
    console.log('  sdsm extract --his-data data/sample_his_drugs.csv --emr-data data/sample_emr_records.json --no-llm');
    process.exit(1);
}

let exitCode = 0;

if (command === 'extract') {
    // Parse extract options
    const hisDataIdx = args.indexOf('--his-data');
    const emrDataIdx = args.indexOf('--emr-data');
    const noLlm = args.includes('--no-llm');
    const verbose = args.includes('--verbose') || args.includes('-v');

    if (hisDataIdx === -1 || emrDataIdx === -1) {
        console.error(chalk.red('错误: extract 需要 --his-data 和 --emr-data 参数'));
        process.exit(1);
    }

    const hisData = args[hisDataIdx + 1];
    const emrData = args[emrDataIdx + 1];

    const pyArgs = ['-m', 'src.cli.main'];
    if (verbose) pyArgs.push('--verbose');
    pyArgs.push('extract', '--his-data', hisData, '--emr-data', emrData);
    if (noLlm) pyArgs.push('--no-llm');

    exitCode = runPython(pyArgs, verbose);
    if (exitCode === 0) {
        console.log(chalk.green('\n症状和因果关系提取完成！'));
    }
} else if (command === 'detect') {
    const judgmentsIdx = args.indexOf('--judgments');
    const methodIdx = args.indexOf('--method');
    const significantOnly = args.includes('--significant-only');
    const outputIdx = args.indexOf('--output');
    const verbose = args.includes('--verbose') || args.includes('-v');

    if (judgmentsIdx === -1) {
        console.error(chalk.red('错误: detect 需要 --judgments 参数'));
        process.exit(1);
    }

    const judgments = args[judgmentsIdx + 1];
    const method = methodIdx !== -1 ? args[methodIdx + 1] : 'both';
    const output = outputIdx !== -1 ? args[outputIdx + 1] : 'output/signals.json';

    const pyArgs = ['-m', 'src.cli.main'];
    if (verbose) pyArgs.push('--verbose');
    pyArgs.push('detect', '--judgments', judgments, '--method', method, '--output', output);
    if (significantOnly) pyArgs.push('--significant-only');

    exitCode = runPython(pyArgs, verbose);
    if (exitCode === 0) {
        console.log(chalk.green('\n信号检测完成！'));
    }
} else if (command === 'report') {
    const signalsIdx = args.indexOf('--signals');
    const noNarrative = args.includes('--no-narrative');
    const noLlm = args.includes('--no-llm');
    const maxNarrativesIdx = args.indexOf('--max-narratives');
    const outputDirIdx = args.indexOf('--output-dir');
    const verbose = args.includes('--verbose') || args.includes('-v');

    if (signalsIdx === -1) {
        console.error(chalk.red('错误: report 需要 --signals 参数'));
        process.exit(1);
    }

    const signals = args[signalsIdx + 1];
    const maxNarratives = maxNarrativesIdx !== -1 ? args[maxNarrativesIdx + 1] : '10';
    const outputDir = outputDirIdx !== -1 ? args[outputDirIdx + 1] : 'output';

    const pyArgs = ['-m', 'src.cli.main'];
    if (verbose) pyArgs.push('--verbose');
    pyArgs.push('report', '--signals', signals, '--output-dir', outputDir, '--max-narratives', maxNarratives);
    if (noNarrative) pyArgs.push('--no-narrative');
    if (noLlm) pyArgs.push('--no-llm');

    exitCode = runPython(pyArgs, verbose);
    if (exitCode === 0) {
        console.log(chalk.green('\n报告生成完成！'));
    }
} else if (command === 'all') {
    const hisDataIdx = args.indexOf('--his-data');
    const emrDataIdx = args.indexOf('--emr-data');
    const methodIdx = args.indexOf('--method');
    const noLlm = args.includes('--no-llm');
    const outputDirIdx = args.indexOf('--output-dir');
    const outputGraph = args.includes('--output-graph');
    const verbose = args.includes('--verbose') || args.includes('-v');

    if (hisDataIdx === -1 || emrDataIdx === -1) {
        console.error(chalk.red('错误: all 需要 --his-data 和 --emr-data 参数'));
        process.exit(1);
    }

    const hisData = args[hisDataIdx + 1];
    const emrData = args[emrDataIdx + 1];
    const method = methodIdx !== -1 ? args[methodIdx + 1] : 'both';
    const outputDir = outputDirIdx !== -1 ? args[outputDirIdx + 1] : 'output';

    const pyArgs = ['-m', 'src.cli.main'];
    if (verbose) pyArgs.push('--verbose');
    pyArgs.push('all', '--his-data', hisData, '--emr-data', emrData, '--method', method, '--output-dir', outputDir);
    if (noLlm) pyArgs.push('--no-llm');
    if (outputGraph) pyArgs.push('--output-graph');

    exitCode = runPython(pyArgs, verbose);
    if (exitCode === 0) {
        console.log(chalk.green('\n完整流程执行完成！'));
    }
} else {
    console.error(chalk.red(`错误: 未知命令 '${command}'`));
    exitCode = 1;
}

if (exitCode !== 0) {
    console.error(chalk.red(`\n命令执行失败，错误代码: ${exitCode}`));
}

process.exit(exitCode);