/** A mode chosen by a URL parameter: `fields` maps each input of the dialog's form, by name, to where its value is kept for reuse, with what it starts as. */
export type Mode = {
  param: string
  isOn: boolean
  labels: { on: string; off: string }
  fields: Record<string, { storage: string; initial?: string }>
}

/**
 * The sources are chosen when the page loads, so switching a mode reloads the page with or without its URL parameter.
 * Turning it on always asks for the fields first, prefilled with what was kept from last time; the dialog's submit button returns the parameter's name.
 */
export function bindModeToggle(toggle: HTMLButtonElement, dialog: HTMLDialogElement, { param, isOn, labels, fields }: Mode) {
  const form = dialog.querySelector("form")!
  const inputOf = (name: string) => form.elements.namedItem(name) as HTMLInputElement
  toggle.setAttribute("aria-pressed", `${isOn}`)
  toggle.querySelector("b")!.textContent = isOn ? labels.on : labels.off

  toggle.addEventListener("click", () => {
    if (isOn) return reloadWith(param, false)
    for (const [name, { storage, initial }] of Object.entries(fields)) inputOf(name).value = localStorage.getItem(storage) ?? initial ?? ""
    dialog.showModal()
  })
  dialog.addEventListener("close", () => {
    const choice = dialog.returnValue
    dialog.returnValue = ""
    if (choice !== param) return
    for (const [name, { storage }] of Object.entries(fields)) localStorage.setItem(storage, inputOf(name).value.trim())
    reloadWith(param, true)
  })
}

function reloadWith(param: string, isOn: boolean) {
  const url = new URL(location.href)
  if (isOn) url.searchParams.set(param, "true")
  else url.searchParams.delete(param)
  location.assign(url)
}
