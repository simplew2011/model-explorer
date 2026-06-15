/**
 * @license
 * Copyright 2024 The Model Explorer Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

import {CommonModule} from '@angular/common';
import {
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  effect,
  Input,
  signal,
  viewChildren,
} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';

import {AppService} from './app_service';
import {CustomLegendItem} from './common/types';
import {I18nPipe, I18nService} from '../../services/i18n_service';

/**
 * The panel that shows the lengends.
 */
@Component({
  standalone: true,
  selector: 'legends-panel',
  imports: [CommonModule, I18nPipe, MatIconModule],
  templateUrl: './legends_panel.ng.html',
  styleUrls: ['./legends_panel.scss'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LegendsPanel {
  @Input({required: true}) paneId!: string;
  readonly legendItems = viewChildren('item');

  showSelectedNodeKey = false;
  isSelectedNodeGroup = false;
  hasArtificialLayers = false;

  protected showPanel = signal<boolean>(true);
  protected showDivider = signal<boolean>(true);

  constructor(
    private readonly appService: AppService,
    private readonly changeDetectorRef: ChangeDetectorRef,
    readonly i18n: I18nService,
  ) {
    effect(() => {
      const pane = this.appService.getPaneById(this.paneId);
      if (!pane) {
        return;
      }

      this.hasArtificialLayers = pane.hasArtificialLayers === true;
      const selectedNodeInfo = pane.selectedNodeInfo;
      if (!selectedNodeInfo) {
        this.showSelectedNodeKey = false;
        this.changeDetectorRef.markForCheck();
        return;
      }

      this.showSelectedNodeKey = selectedNodeInfo.nodeId !== '';
      this.isSelectedNodeGroup = selectedNodeInfo.isGroupNode;
      this.changeDetectorRef.markForCheck();
    });

    effect(() => {
      const legendItems = this.legendItems();
      this.showDivider.set(legendItems.length > 0);
      this.showPanel.set(legendItems.length > 0 || !this.hideShortcuts);
    });
  }

  get opLabel(): string {
    return this.appService.config()?.legendConfig?.renameOpTo ?? this.i18n.translate('Op');
  }

  get layerLabel(): string {
    return this.appService.config()?.legendConfig?.renameLayerTo ?? this.i18n.translate('Layer');
  }

  get inputsLabel(): string {
    return this.appService.config()?.legendConfig?.renameInputsTo ?? this.i18n.translate('Inputs');
  }

  get outputsLabel(): string {
    return this.appService.config()?.legendConfig?.renameOutputsTo ?? this.i18n.translate('Outputs');
  }

  get selectedItemLabel(): string {
    const config = this.appService.config();
    if (this.isSelectedNodeGroup) {
      const layerName = config?.legendConfig?.renameLayerTo ?? this.i18n.translate('Layer');
      return `${this.i18n.translate('Selected')} ${layerName.toLowerCase()}`;
    } else {
      const opName = config?.legendConfig?.renameOpTo ?? this.i18n.translate('Op');
      return `${this.i18n.translate('Selected')} ${opName.toLowerCase()}`;
    }
  }

  get identicalLayerLabel(): string {
    const layerName = this.appService.config()?.legendConfig?.renameLayerTo ?? this.i18n.translate('Layer');
    return `${this.i18n.translate('Identical')} ${layerName.toLowerCase()} ${this.i18n.translate('(if any)')}`;
  }

  get hideOp(): boolean {
    return this.appService.config()?.legendConfig?.hideOp ?? false;
  }

  get hideLayer(): boolean {
    return this.appService.config()?.legendConfig?.hideLayer ?? false;
  }

  get hideArtificialLayers(): boolean {
    return (
      this.appService.config()?.legendConfig?.hideArtificialLayers ?? false
    );
  }

  get hideSelectedOp(): boolean {
    return this.appService.config()?.legendConfig?.hideSelectedOp ?? false;
  }

  get hideSelectedLayer(): boolean {
    return this.appService.config()?.legendConfig?.hideSelectedLayer ?? false;
  }

  get hideIdenticalLayers(): boolean {
    return this.appService.config()?.legendConfig?.hideIdenticalLayers ?? false;
  }

  get hideInputs(): boolean {
    return this.appService.config()?.legendConfig?.hideInputs ?? false;
  }

  get hideOutputs(): boolean {
    return this.appService.config()?.legendConfig?.hideOutputs ?? false;
  }

  get hideShortcuts(): boolean {
    return this.appService.config()?.legendConfig?.hideShortcuts ?? false;
  }

  get customLegendItems(): CustomLegendItem[] {
    return this.appService.config()?.legendConfig?.customLegendItems ?? [];
  }
}
