const $ = selector => document.querySelector(selector)
const slides = [...document.querySelectorAll('section')]
const menu = $('#menu')
const viewer = $('#viewer')
const fallback = $('#viewer a')
const file = $('input')
let current = 0
let localURL

function resize() {
  $('main').style.setProperty('--scale', Math.min(innerWidth / 1280, innerHeight / 720))
}
resize()
addEventListener('resize', resize)

function show(index) {
  current = Math.max(0, Math.min(index, slides.length - 1))
  slides.forEach((slide, i) => {
    slide.classList.toggle('active', i === current)
    const item = $('nav').children[i]
    if (i === current) item.setAttribute('aria-current','page')
    else item.removeAttribute('aria-current')
  })
  const slide = slides[current]
  $('#topic').textContent = slide.dataset.topic
  $('output').value = String(current + 1).padStart(2,'0') + ' / ' + slides.length
  $('progress').value = current + 1
  $('#prev').disabled = !current
  $('#next').disabled = current === slides.length - 1
  history.replaceState(null, '', '#' + slide.id)
}

slides.forEach((slide,i) => {
  const button = document.createElement('button')
  const title = slide.querySelector('h2').textContent
  const label = slide.querySelector('.drive-play') ? title : slide.dataset.topic
  button.textContent = String(i+1).padStart(2,'0') + '   ' + label
  button.onclick = () => { menu.close(); show(i) }
  $('nav').append(button)
})
function route() {
  show(slides.findIndex(slide => slide.id === location.hash.slice(1)))
}
route()
addEventListener('hashchange', route)
$('#prev').onclick = () => show(current - 1)
$('#next').onclick = () => show(current + 1)
$('#overview').onclick = () => menu.showModal()
$('#screen').onclick = () => document.fullscreenElement
  ? document.exitFullscreen() : document.documentElement.requestFullscreen()

document.querySelectorAll('a').forEach(link => {
  link.target = '_blank'
  link.rel = 'noopener noreferrer'
})

function display(node, link) {
  fallback.hidden = !link
  if (link) fallback.href = link.href
  $('#viewer div').replaceChildren(node)
  viewer.showModal()
}
viewer.onclose = () => {
  $('#viewer div').replaceChildren()
  if (localURL) URL.revokeObjectURL(localURL)
  localURL = null
}
document.querySelectorAll('section img').forEach(image => {
  image.tabIndex = 0
  image.setAttribute('role','button')
  image.title = 'Enlarge figure'
  image.onclick = () => {
    const full = new Image()
    full.src = image.src
    full.alt = image.alt
    display(full)
  }
  image.onkeydown = e => {
    if (['Enter',' '].includes(e.key)) { e.preventDefault(); image.click() }
  }
})
document.querySelectorAll('.drive-play').forEach(button => {
  button.onclick = () => {
    const link = button.nextElementSibling
    const frame = document.createElement('iframe')
    frame.title = button.closest('section').querySelector('h2').textContent
    frame.allow = 'autoplay; fullscreen; picture-in-picture'
    frame.src = link.href.split('/view')[0] + '/preview'
    display(frame, link)
  }
})
// Optional offline playback on the two demonstration slides.
file.onchange = () => {
  if (!file.files.length) return
  const video = document.createElement('video')
  localURL = URL.createObjectURL(file.files[0])
  video.controls = video.autoplay = video.playsInline = true
  video.src = localURL
  display(video)
  file.value = ''
}
addEventListener('keydown', e => {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || $('dialog[open]')) return
  const key = e.key.toLowerCase()
  if (key === ' ' && e.target.closest('button,a')) return
  if (['arrowright','pagedown',' '].includes(key)) show(current+1)
  else if (['arrowleft','pageup'].includes(key)) show(current-1)
  else if (key === 'home') show(0)
  else if (key === 'end') show(slides.length-1)
  else if (key === 'f') $('#screen').click()
  else if (key === 'm') menu.showModal()
  else if (key === 'l' && slides[current].querySelector('.drive-play')) file.click()
  else return
  e.preventDefault()
})
