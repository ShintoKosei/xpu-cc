import { AbilityConstant, UIAbility, Want } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { window } from '@kit.ArkUI';

const HILOG_DOMAIN: number = 0x0D00;
const HILOG_TAG: string = 'XPU_CC_HMOS7';

export default class EntryAbility extends UIAbility {
  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    hilog.info(HILOG_DOMAIN, HILOG_TAG, 'EntryAbility onCreate');
  }

  onDestroy(): void {
    hilog.info(HILOG_DOMAIN, HILOG_TAG, 'EntryAbility onDestroy');
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    hilog.info(HILOG_DOMAIN, HILOG_TAG, 'EntryAbility onWindowStageCreate');
    try {
      const mainWin: window.Window = windowStage.getMainWindowSync();
      mainWin.setWindowKeepScreenOn(true);
    } catch (err) {
      hilog.warn(HILOG_DOMAIN, HILOG_TAG, 'setWindowKeepScreenOn skipped: %{public}s', String(err));
    }

    windowStage.loadContent('pages/Index', (err) => {
      if (err.code) {
        hilog.error(HILOG_DOMAIN, HILOG_TAG, 'loadContent failed: %{public}s', JSON.stringify(err));
        return;
      }
      hilog.info(HILOG_DOMAIN, HILOG_TAG, 'Index page loaded; auto-starting Kirin NPU benchmark');
    });
  }

  onWindowStageDestroy(): void {
    hilog.info(HILOG_DOMAIN, HILOG_TAG, 'EntryAbility onWindowStageDestroy');
  }
}
