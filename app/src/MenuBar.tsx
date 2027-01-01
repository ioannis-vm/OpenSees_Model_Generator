import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import "./menus.css";

/** A command's checked state opts it into menuitemcheckbox semantics. */
export type MenuItem = {
  label: string;
  onClick?: () => void;
  disabled?: boolean;
  checked?: boolean;
  /** Displayed shortcut, also handled for enabled commands (e.g. Ctrl+S). */
  shortcut?: string;
  title?: string;
};

export type MenuGroup = {
  label: string;
  groups: readonly (readonly MenuItem[])[];
};

function enabled(item: MenuItem) {
  return !item.disabled && !!item.onClick;
}

function matchesShortcut(e: globalThis.KeyboardEvent, shortcut: string) {
  const parts = shortcut
    .toLowerCase()
    .split("+")
    .map((part) => part.trim());
  const key = parts.at(-1);
  const wantsControl = parts.includes("ctrl");
  const wantsMeta = parts.includes("meta") || parts.includes("cmd");
  const primary = e.ctrlKey || e.metaKey;
  // Ctrl shortcuts also accept Command on macOS. Shift+Ctrl/Command+Z
  // is a common alternate redo shortcut.
  const redoAlias =
    shortcut.toLowerCase() === "ctrl+y" &&
    primary &&
    e.shiftKey &&
    !e.altKey &&
    e.key.toLowerCase() === "z";
  return (
    !e.repeat &&
    (redoAlias ||
      ((wantsControl ? primary : e.ctrlKey === false) &&
        (wantsMeta ? e.metaKey : wantsControl || !e.metaKey) &&
        e.altKey === parts.includes("alt") &&
        e.shiftKey === parts.includes("shift") &&
        e.key.toLowerCase() === key))
  );
}

/** Desktop-style command menus: no disabled or placeholder command is executed. */
export default function MenuBar({ menus }: { menus: readonly MenuGroup[] }) {
  const id = useId();
  const root = useRef<HTMLDivElement>(null);
  const triggers = useRef<(HTMLButtonElement | null)[]>([]);
  const items = useRef<(HTMLButtonElement | null)[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  const [active, setActive] = useState(0);
  const focusTarget = useRef<"first" | "last" | null>(null);

  function close(restore = false) {
    if (restore && open !== null) triggers.current[open]?.focus();
    setOpen(null);
  }

  function openMenu(index: number, target: "first" | "last" = "first") {
    if (open === index) {
      focusItem(target);
      return;
    }
    focusTarget.current = target;
    setActive(index);
    setOpen(index);
  }

  function focusItem(target: "first" | "last" | "next" | "previous") {
    const available = items.current.filter(
      (item): item is HTMLButtonElement => !!item && !item.disabled,
    );
    if (!available.length) return;
    const index = available.indexOf(
      document.activeElement as HTMLButtonElement,
    );
    const next =
      target === "first"
        ? 0
        : target === "last"
          ? available.length - 1
          : target === "next"
            ? (index + 1) % available.length
            : index < 0
              ? available.length - 1
              : (index - 1 + available.length) % available.length;
    available[next].focus();
  }

  useEffect(() => {
    if (open !== null && focusTarget.current) {
      focusItem(focusTarget.current);
      focusTarget.current = null;
    }
  }, [open]);

  useEffect(() => {
    const outside = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(null);
    };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, []);

  useEffect(() => {
    const shortcut = (e: globalThis.KeyboardEvent) => {
      // A native modal owns keyboard interaction until its OK or Cancel.
      if (e.defaultPrevented || document.querySelector("dialog[open]")) return;
      const command = menus
        .flatMap((menu) => menu.groups.flat())
        .find(
          (item) =>
            enabled(item) && item.shortcut && matchesShortcut(e, item.shortcut),
        );
      if (!command) return;
      // While typing, native text-field undo/redo must not change the model.
      const key = e.key.toLowerCase();
      if (
        (key === "z" || key === "y") &&
        e.target instanceof HTMLElement &&
        e.target.closest('input, textarea, [contenteditable="true"]')
      )
        return;
      e.preventDefault();
      setOpen(null);
      command.onClick?.();
    };
    document.addEventListener("keydown", shortcut);
    return () => document.removeEventListener("keydown", shortcut);
  }, [menus]);

  function switchMenu(index: number, direction: number) {
    const next = (index + direction + menus.length) % menus.length;
    setActive(next);
    if (open !== null) openMenu(next);
    else triggers.current[next]?.focus();
  }

  function triggerKeys(e: KeyboardEvent<HTMLButtonElement>, index: number) {
    switch (e.key) {
      case "ArrowRight":
      case "ArrowLeft":
        e.preventDefault();
        switchMenu(index, e.key === "ArrowRight" ? 1 : -1);
        break;
      case "ArrowDown":
      case "ArrowUp":
      case "Enter":
      case " ":
        e.preventDefault();
        openMenu(index, e.key === "ArrowUp" ? "last" : "first");
        break;
      case "Home":
      case "End": {
        e.preventDefault();
        const target = e.key === "Home" ? 0 : menus.length - 1;
        setActive(target);
        if (open !== null) openMenu(target);
        else triggers.current[target]?.focus();
        break;
      }
      case "Escape":
        e.preventDefault();
        close(true);
        break;
    }
  }

  function menuKeys(e: KeyboardEvent<HTMLDivElement>, index: number) {
    switch (e.key) {
      case "ArrowDown":
      case "ArrowUp":
      case "Home":
      case "End":
        e.preventDefault();
        focusItem(
          e.key === "ArrowDown"
            ? "next"
            : e.key === "ArrowUp"
              ? "previous"
              : e.key === "Home"
                ? "first"
                : "last",
        );
        break;
      case "ArrowRight":
      case "ArrowLeft":
        e.preventDefault();
        switchMenu(index, e.key === "ArrowRight" ? 1 : -1);
        break;
      case "Escape":
        e.preventDefault();
        e.stopPropagation();
        close(true);
        break;
      case "Tab":
        // Leave the menu; don't trap users in the command bar.
        close(true);
        break;
    }
  }

  function run(item: MenuItem) {
    if (!enabled(item)) return;
    close(true);
    item.onClick?.();
  }

  return (
    <div
      ref={root}
      className="studio-menubar"
      role="menubar"
      aria-label="OSMG application menu"
      onBlur={(e) => {
        if (e.relatedTarget && !root.current?.contains(e.relatedTarget as Node))
          setOpen(null);
      }}
    >
      {menus.map((menu, index) => (
        <div key={menu.label} className="studio-menu">
          <button
            ref={(node) => {
              triggers.current[index] = node;
            }}
            type="button"
            role="menuitem"
            id={`${id}-trigger-${index}`}
            aria-haspopup="menu"
            aria-expanded={open === index}
            aria-controls={open === index ? `${id}-menu-${index}` : undefined}
            tabIndex={active === index ? 0 : -1}
            className={`studio-menu-trigger ${open === index ? "is-open" : ""}`}
            onFocus={() => setActive(index)}
            onClick={() => (open === index ? close() : openMenu(index))}
            onKeyDown={(e) => triggerKeys(e, index)}
            onPointerEnter={(e) => {
              if (open !== null && open !== index && e.pointerType === "mouse")
                openMenu(index);
            }}
          >
            {menu.label}
          </button>
          {open === index && (
            <div
              className="studio-menu-popup"
              role="menu"
              aria-labelledby={`${id}-trigger-${index}`}
              id={`${id}-menu-${index}`}
              onKeyDown={(e) => menuKeys(e, index)}
            >
              {menu.groups.map((group, groupIndex) => (
                <div key={groupIndex} role="group">
                  {groupIndex > 0 && (
                    <div className="studio-menu-separator" role="separator" />
                  )}
                  {group.map((item, itemIndex) => {
                    const refIndex =
                      menu.groups
                        .slice(0, groupIndex)
                        .reduce((sum, items) => sum + items.length, 0) +
                      itemIndex;
                    return (
                      <button
                        key={item.label}
                        ref={(node) => {
                          items.current[refIndex] = node;
                        }}
                        type="button"
                        role={
                          item.checked === undefined
                            ? "menuitem"
                            : "menuitemcheckbox"
                        }
                        aria-checked={item.checked}
                        tabIndex={-1}
                        disabled={!enabled(item)}
                        title={
                          item.title ||
                          (!item.onClick
                            ? "Not available in this version"
                            : undefined)
                        }
                        className="studio-menu-command"
                        onClick={() => run(item)}
                      >
                        <span aria-hidden="true" className="studio-menu-check">
                          {item.checked ? "✓" : ""}
                        </span>
                        <span>{item.label}</span>
                        <span className="studio-menu-shortcut">
                          {item.shortcut ?? ""}
                        </span>
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
