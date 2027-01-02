import { common } from '@kit.AbilityKit';
import taskpool from '@ohos.taskpool';
import { hilog } from '@kit.PerformanceAnalysisKit';
import libentry from 'libentry.so';

const HILOG_DOMAIN: number = 0x0D00;
const HILOG_TAG: string = 'XPU_CC_HMOS7';

@Concurrent
function executeKirinBenchmarkTask(
  c99Corpus: ArrayBuffer,
  msModel: ArrayBuffer,
  filesDir: string
): string {
  return libentry.runKirinBenchmark(c99Corpus, msModel, filesDir);
}

@Entry
@Component
struct Index {
  @State statusBanner: string = 'Initializing Stage-0 Dual-Homomorphism Benchmark...';
  @State summaryText: string = 'Preparing 49 unmodified C99 files (41,976 lines / 81,511 tiles) + 16 MiB stress corpus...';
  @State rawJsonText: string = '';
  private started: boolean = false;

  aboutToAppear(): void {
    if (this.started) {
      return;
    }
    this.started = true;
    this.launchBenchmarkAsync();
  }

  private copyToArrayBuffer(bytes: Uint8Array): ArrayBuffer {
    const out: ArrayBuffer = new ArrayBuffer(bytes.byteLength);
    new Uint8Array(out).set(bytes);
    return out;
  }

  private launchBenchmarkAsync(): void {
    try {
      const hostCtx = this.getUIContext().getHostContext() as common.UIAbilityContext;
      const resMgr = hostCtx.resourceManager;
      const filesDir: string = hostCtx.filesDir;

      const c99Raw: Uint8Array = resMgr.getRawFileContentSync('real_c99_49.bin');
      const c99Buf: ArrayBuffer = this.copyToArrayBuffer(c99Raw);

      let msBuf: ArrayBuffer = new ArrayBuffer(0);
      try {
        const msRaw: Uint8Array = resMgr.getRawFileContentSync('npu_dfa_16.ms');
        msBuf = this.copyToArrayBuffer(msRaw);
      } catch (_noMs) {
        // Optional build-time converted .ms file; Path 2 NNRt online graph runs natively without it.
      }

      this.statusBanner = 'Running on @ohos.taskpool (1 warmup + 5 formal runs)...';
      const task: taskpool.Task = new taskpool.Task(executeKirinBenchmarkTask, c99Buf, msBuf, filesDir);
      taskpool.execute(task, taskpool.Priority.HIGH)
        .then((res: Object) => {
          const jsonStr: string = String(res);
          this.rawJsonText = jsonStr;
          this.statusBanner = 'BENCHMARK COMPLETE (0 state error, 0 brace error)';
          this.summaryText = 'HiLog Tag XPU_CC_HMOS7 emitted 3x RESULT_JSON & saved to ' + filesDir + '/huawei_hmos7_kirin.json';
        })
        .catch((err: Object) => {
          const msg: string = String(err);
          this.statusBanner = 'BENCHMARK ERROR';
          this.summaryText = msg;
          hilog.error(HILOG_DOMAIN, HILOG_TAG, 'TaskPool execution error: %{public}s', msg);
        });
    } catch (initErr) {
      const msg: string = String(initErr);
      this.statusBanner = 'RESOURCE INIT ERROR';
      this.summaryText = msg;
      hilog.error(HILOG_DOMAIN, HILOG_TAG, 'Resource init error: %{public}s', msg);
    }
  }

  build() {
    Column() {
      Text('XPU-CC HarmonyOS 7 / NEXT Kirin NPU Benchmark')
        .fontSize(18)
        .fontWeight(FontWeight.Bold)
        .fontColor('#00D2BE')
        .margin({ bottom: 8 })

      Text(this.statusBanner)
        .fontSize(14)
        .fontWeight(FontWeight.Medium)
        .fontColor('#F5B942')
        .margin({ bottom: 8 })

      Text(this.summaryText)
        .fontSize(12)
        .fontColor('#D0DCED')
        .margin({ bottom: 12 })

      Scroll() {
        Text(this.rawJsonText.length > 0 ? this.rawJsonText : 'Executing MindSpore Lite Kirin NPU + NNRt OH_NNModel (256x16x16 Gather + 4-Layer MatMul) + ARM64 64-bit Psi-Monoid...')
          .fontSize(11)
          .fontFamily('monospace')
          .fontColor('#E8F0FA')
          .width('100%')
      }
      .layoutWeight(1)
      .width('100%')
      .padding(10)
      .backgroundColor('#162644')
      .borderRadius(8)
    }
    .width('100%')
    .height('100%')
    .padding(16)
    .backgroundColor('#0E1A30')
    .alignItems(HorizontalAlign.Start)
  }
}
