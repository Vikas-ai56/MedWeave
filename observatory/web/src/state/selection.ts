import { createStore, useStore } from "./store";

/** The hospital open in the inspector, and the one under the pointer; shared by the globe and the views. */
export interface Selection {
  selected: string | null;
  hovered: string | null;
}

export const selectionStore = createStore<Selection>({ selected: null, hovered: null });

export const useSelected = () => useStore(selectionStore, (s) => s.selected);
export const select = (id: string | null) => selectionStore.set((s) => ({ ...s, selected: id }));
export const hover = (id: string | null) => selectionStore.set((s) => (s.hovered === id ? s : { ...s, hovered: id }));
