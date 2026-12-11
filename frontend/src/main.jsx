import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ArrowLeft, ArrowRight, CalendarDays, Check, ChevronDown, CircleCheck, ClipboardList, Clock3,
  Copy, FileText, ImagePlus, LoaderCircle, LockKeyhole, Send, ShieldCheck, X,
} from 'lucide-react';
import './styles.css';

const steps = [
  { label: 'Incident details', heading: 'Tell us what happened', description: 'We’ll use these details to find your policy and understand the incident.', icon: ClipboardList },
  { label: 'Your files', heading: 'Add your files', description: 'Upload photos of the damage and your repair estimate.', icon: ImagePlus },
  { label: 'Review and send', heading: 'Review your claim', description: 'Make sure everything looks right before you send it.', icon: Send },
];
const incidentTypes = {
  collision: 'Collision or accident',
  theft: 'Theft or attempted theft',
  glass: 'Glass damage',
  mechanical_failure: 'Mechanical breakdown',
  other: 'Something else',
};
const empty = { policy_id: '', incident_date: '', incident_type: '', description: '', past_claims: '', estimated_amount_eur: '' };
const detailFields = ['policy_id', 'incident_date', 'incident_type', 'description', 'past_claims'];
const claimChecks = [
  ['intake', 'Verifying your claim and policy', 0],
  ['form', 'Reading your incident details', 1],
  ['document', 'Reading your repair estimate', 1],
  ['image', 'Checking your damage photos', 1],
  ['fraud', 'Checking for inconsistencies', 2],
  ['evidence_gate', 'Comparing your files with your policy', 2],
  ['arbitrate', 'Reviewing the coverage decision', 3],
  ['router', 'Preparing your claim result', 4],
];
const photoTypes = ['jpg', 'jpeg', 'png', 'webp'];
const maxFileSize = 10 * 1024 ** 2;
const dateForInput = () => {
  const now = new Date();
  return [now.getFullYear(), now.getMonth() + 1, now.getDate()]
    .map((part) => String(part).padStart(2, '0'))
    .join('-');
};
const displayDate = (value) => new Intl.DateTimeFormat('en', { dateStyle: 'long' }).format(new Date(value + 'T12:00:00'));
const formatAmount = (value) => new Intl.NumberFormat('en', { style: 'currency', currency: 'EUR' }).format(value);
const fileSize = (file) => file.size >= 1024 ** 2
  ? `${(file.size / 1024 ** 2).toFixed(1)} MB`
  : `${Math.max(1, Math.round(file.size / 1024))} KB`;

function Field({ label, name, help, error, children }) {
  return (
    <div className="field">
      <label htmlFor={name}>{label}</label>
      {help && <p className="hint" id={name + '-hint'}>{help}</p>}
      {React.cloneElement(children, {
        id: name,
        name,
        'aria-invalid': Boolean(error),
        'aria-describedby': [help && name + '-hint', error && name + '-error'].filter(Boolean).join(' ') || undefined,
      })}
      {error && <p className="error" id={name + '-error'}>{error}</p>}
    </div>
  );
}

function Upload({ name, label, hint, files, error, accept, multiple, onPick, onRemove }) {
  const picker = useRef(null);
  const [dragging, setDragging] = useState(false);
  const Icon = multiple ? ImagePlus : FileText;
  return (
    <section className="upload-group" aria-labelledby={name + '-label'}>
      <div className="upload-title">
        <h3 id={name + '-label'}>{label}</h3>
        {multiple && <span>{files.length} of 6 added</span>}
      </div>
      <input
        ref={picker}
        type="file"
        hidden
        accept={accept}
        multiple={multiple}
        onChange={(event) => {
          onPick(Array.from(event.target.files));
          event.target.value = '';
        }}
      />
      <button
        className={`dropzone ${dragging ? 'dragging' : ''}`}
        id={name}
        type="button"
        aria-describedby={name + '-hint' + (error ? ' ' + name + '-error' : '')}
        onClick={() => picker.current.click()}
        onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          onPick(Array.from(event.dataTransfer.files));
        }}
      >
        <span className="upload-icon"><Icon size={20} /></span>
        <span>
          <strong>{multiple ? 'Choose photos' : files.length ? 'Replace estimate' : 'Choose a file'}</strong>
          <span className="hint" id={name + '-hint'}>{hint}</span>
        </span>
      </button>
      {error && <p className="error" id={name + '-error'} role="alert">{error}</p>}
      {files.length > 0 && <ul className="file-list">
        {files.map((file, index) => (
          <li key={`${file.name}-${index}`}>
            <Icon size={17} aria-hidden="true" />
            <span className="file-name">{file.name}</span>
            <span className="file-size">{fileSize(file)}</span>
            <button type="button" className="icon-button" aria-label={`Remove ${file.name}`} onClick={() => onRemove(index)}>
              <X size={16} />
            </button>
          </li>
        ))}
      </ul>}
    </section>
  );
}

function StepList({ step }) {
  return (
    <nav aria-label="Claim progress">
      <ol className="step-list">
        {steps.map(({ label, icon: Icon }, index) => (
          <li key={label} className={index === step ? 'active' : index < step ? 'done' : ''} aria-current={index === step ? 'step' : undefined}>
            <span className="step-icon">{index < step ? <Check size={17} /> : <Icon size={18} />}</span>
            <span>{label}</span>
          </li>
        ))}
      </ol>
    </nav>
  );
}

async function readClaimResult(response, onCheck) {
  if (!response.headers.get('content-type')?.includes('application/x-ndjson')) {
    const data = await response.json();
    return { type: response.ok ? 'result' : 'error', data };
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  let outcome;
  try {
    while (!outcome) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.type === 'check') onCheck(event.name);
        else outcome = event;
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!outcome) throw new Error('The connection closed before the result arrived.');
  return outcome;
}

function ClaimChecks({ completed, finished = false }) {
  const activeGroup = claimChecks.find(([name]) => !completed.includes(name))?.[2];
  const visible = finished ? claimChecks.filter(([name]) => completed.includes(name)) : claimChecks;
  return (
    <ul className="claim-checks" aria-label={finished ? 'Checks completed' : 'Claim processing progress'}>
      {visible.map(([name, label, group]) => {
        const done = completed.includes(name);
        const active = !done && group === activeGroup;
        return (
          <li key={name} className={done ? 'check-done' : active ? 'check-active' : ''}>
            {done ? <Check size={16} /> : active ? <LoaderCircle size={16} className="spin" /> : <Clock3 size={16} />}
            <span>{label}</span>
            <span className="check-status">{done ? 'Done' : active ? 'In progress' : 'Waiting'}</span>
          </li>
        );
      })}
    </ul>
  );
}

function ClaimProgress({ completed, titleRef }) {
  return (
    <section className="card receipt" aria-labelledby="step-title" aria-busy="true">
      <h2 id="step-title" ref={titleRef} tabIndex={-1}>Checking your claim</h2>
      <p>We’re reviewing your details and files. Your result will appear here.</p>
      <ClaimChecks completed={completed} />
    </section>
  );
}

function ExamplePicker({ dialogRef, examples, error, loading, hasDraft, onSelect, onRetry }) {
  return (
    <dialog
      className="examples-dialog"
      ref={dialogRef}
      aria-labelledby="examples-title"
      onCancel={(event) => { if (loading) event.preventDefault(); }}
    >
      <div className="examples-heading">
        <div>
          <h2 id="examples-title">Choose an example</h2>
          <p>{hasDraft ? 'Choosing an example replaces the details and files in this form.' : 'Each example uses a generated vehicle image.'}</p>
        </div>
        <button type="button" className="icon-button" aria-label="Close examples" disabled={loading} onClick={() => dialogRef.current.close()}>
          <X size={19} />
        </button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {examples ? (
        <ul className="examples-list">
          {examples.map((example) => (
            <li key={example.id}>
              <button type="button" disabled={loading} onClick={() => onSelect(example)}>
                <span>
                  <strong>{example.title}</strong>
                  <span className="example-summary">{example.summary}</span>
                </span>
                <span className="example-expected">Expected: {example.expected}</span>
              </button>
            </li>
          ))}
        </ul>
      ) : error ? (
        <button type="button" className="secondary" onClick={onRetry}>Retry loading examples</button>
      ) : (
        <p className="hint" role="status">Loading examples…</p>
      )}
      {loading && examples && <p className="hint" role="status">Loading the claim and attachments…</p>}
    </dialog>
  );
}

function Receipt({ result, completed, onRestart, titleRef }) {
  const [copied, setCopied] = useState(false);
  const covered = result.status === 'covered';
  const excluded = result.status === 'not_covered';
  const heading = covered ? 'Your claim is covered' : excluded ? 'Your claim is not covered' : 'Your claim needs review';
  const description = covered ? 'We applied your policy deductible to the verified repair estimate.'
    : excluded ? result.reason || 'Your policy does not cover this incident.'
    : 'Your claim is with a claims specialist for review. A coverage decision is still pending.';
  return (
    <section className="card receipt" aria-labelledby="step-title">
      <span className={'receipt-icon' + (covered ? '' : ' neutral')}>
        {covered ? <CircleCheck size={33} strokeWidth={1.7} /> : excluded ? <FileText size={31} /> : <Clock3 size={31} />}
      </span>
      <h2 id="step-title" ref={titleRef} tabIndex={-1}>{heading}</h2>
      <p>{description}</p>
      {covered && result.eligible_amount_eur != null && (
        <div className="claim-amount">
          <span>Eligible amount</span>
          <strong>{formatAmount(result.eligible_amount_eur)}</strong>
        </div>
      )}
      {!!completed.length && (
        <details className="completed-checks">
          <summary>See the checks we ran</summary>
          <ClaimChecks completed={completed} finished />
        </details>
      )}
      <div className="reference">
        <label htmlFor="reference">Your claim reference</label>
        <div>
          <input id="reference" value={result.reference} readOnly onFocus={(event) => event.target.select()} />
          <button type="button" className="icon-button" aria-label="Copy claim reference" onClick={async () => {
            try {
              await navigator.clipboard.writeText(result.reference);
              setCopied(true);
            } catch {
              const reference = document.getElementById('reference');
              reference.focus();
              reference.select();
            }
          }}>{copied ? <Check size={18} /> : <Copy size={18} />}</button>
        </div>
        <span className="hint" role="status">{copied ? 'Reference copied.' : 'Keep this reference for your records.'}</span>
      </div>
      <button type="button" className="secondary" onClick={onRestart}>Start another claim <ArrowRight size={17} /></button>
    </section>
  );
}

function App() {
  const [step, setStep] = useState(0);
  const [values, setValues] = useState(empty);
  const [photos, setPhotos] = useState([]);
  const [estimate, setEstimate] = useState([]);
  const [errors, setErrors] = useState({});
  const [message, setMessage] = useState('');
  const [pending, setPending] = useState(false);
  const [samplePending, setSamplePending] = useState(false);
  const [examples, setExamples] = useState(null);
  const [examplesError, setExamplesError] = useState('');
  const [result, setResult] = useState(null);
  const [completed, setCompleted] = useState([]);
  const [returnToReview, setReturnToReview] = useState(false);
  const [focusField, setFocusField] = useState('');
  const titleRef = useRef(null);
  const examplesDialog = useRef(null);
  const activeRequest = useRef(null);
  const firstRender = useRef(true);

  useEffect(() => {
    if (firstRender.current) {
      firstRender.current = false;
      return;
    }
    titleRef.current?.focus();
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }, [step, result, pending]);

  useEffect(() => {
    if (focusField) {
      document.getElementById(focusField)?.focus();
      setFocusField('');
    }
  }, [focusField, step]);

  function clearError(name) {
    setErrors((previous) => ({ ...previous, [name]: undefined }));
    setMessage('');
  }

  function fieldChange(event) {
    const { name, value } = event.target;
    activeRequest.current = null;
    setValues((previous) => ({ ...previous, [name]: value }));
    clearError(name);
  }

  function addFiles(field, incoming) {
    if (!incoming.length) return;
    const isPhoto = field === 'photos';
    const allowed = isPhoto ? photoTypes : ['pdf', 'txt'];
    const valid = incoming.every((file) => allowed.includes(file.name.split('.').at(-1).toLowerCase()));
    const next = isPhoto
      ? [...photos, ...incoming.filter((file) => !photos.some((item) => item.name === file.name && item.size === file.size && item.lastModified === file.lastModified))]
      : incoming;
    let error;
    if (!valid) error = isPhoto ? 'Choose JPG, PNG, or WebP photos.' : 'Choose a PDF or text file.';
    else if (incoming.some((file) => !file.size || file.size > maxFileSize)) error = 'Choose files smaller than 10 MB.';
    else if (next.length > (isPhoto ? 6 : 1)) error = isPhoto ? 'You can add up to 6 photos.' : 'Choose one repair estimate.';
    else if ([...next, ...(isPhoto ? estimate : photos)].reduce((sum, file) => sum + file.size, 0) >= 39 * 1024 ** 2) {
      error = 'The combined files are too large. Choose a smaller file.';
    }
    if (error) {
      setErrors((previous) => ({ ...previous, [field]: error }));
      return;
    }
    activeRequest.current = null;
    if (isPhoto) setPhotos(next);
    else setEstimate(next);
    clearError(field);
  }

  function removeFile(field, index) {
    activeRequest.current = null;
    if (field === 'photos') setPhotos(photos.filter((_, position) => position !== index));
    else setEstimate([]);
    clearError(field);
  }

  function validate() {
    const issues = {};
    if (step === 0) {
      if (!values.policy_id.trim()) issues.policy_id = 'Enter your policy number.';
      if (!values.incident_date || values.incident_date > dateForInput()) issues.incident_date = 'Enter today’s date or an earlier date.';
      if (!values.incident_type) issues.incident_type = 'Choose what happened.';
      if (!values.description.trim()) issues.description = 'Tell us briefly what happened.';
      if (values.past_claims.trim() && !/^\d{1,3}$/.test(values.past_claims.trim())) {
        issues.past_claims = 'Enter the number of previous claims, or leave it blank.';
      }
    }
    if (step === 1) {
      if (!photos.length) issues.photos = 'Add at least one photo showing the damage.';
      if (!estimate.length) issues.estimate = 'Add your repair estimate.';
      const amount = values.estimated_amount_eur.trim();
      if (!/^\d+(?:[.,]\d{1,2})?$/.test(amount) || Number(amount.replace(',', '.')) > 1_000_000) {
        issues.estimated_amount_eur = 'Enter the total from your estimate in euros.';
      }
    }
    setErrors(issues);
    setFocusField(Object.keys(issues)[0] || '');
    return !Object.keys(issues).length;
  }

  async function submit(event) {
    event.preventDefault();
    setMessage('');
    if (step < 2) {
      if (!validate()) return;
      setStep(returnToReview ? 2 : step + 1);
      setReturnToReview(false);
      return;
    }
    if (pending) return;
    setCompleted([]);
    setPending(true);
    activeRequest.current ??= crypto.randomUUID();
    const body = new FormData();
    Object.entries(values).forEach(([name, value]) => body.append(name,
      name === 'estimated_amount_eur' ? value.trim().replace(',', '.') : value));
    body.append('request_id', activeRequest.current);
    photos.forEach((file) => body.append('photos', file));
    body.append('estimate', estimate[0]);
    try {
      const response = await fetch('/api/claims', {
        method: 'POST',
        headers: { Accept: 'application/x-ndjson' },
        body,
      });
      const { type, data } = await readClaimResult(response, (name) => {
        setCompleted((checks) => checks.includes(name) ? checks : [...checks, name]);
      });
      if (type === 'result') setResult(data);
      else if (data.field) {
        setErrors({ [data.field]: data.message });
        setStep(detailFields.includes(data.field) ? 0 : 1);
        setReturnToReview(true);
        setFocusField(data.field);
      } else setMessage(data.message);
    } catch {
      setMessage('We couldn’t send your claim. Your entries are still here. Try again.');
    } finally {
      setPending(false);
    }
  }

  async function fetchExamples() {
    setExamplesError('');
    try {
      const response = await fetch('/api/examples');
      if (!response.ok) throw new Error('Examples unavailable');
      setExamples(await response.json());
    } catch {
      setExamplesError('The examples couldn’t load. Try again.');
    }
  }

  function openExamples() {
    examplesDialog.current.showModal();
    if (!examples) fetchExamples();
  }

  async function loadSample(example) {
    setSamplePending(true);
    setExamplesError('');
    try {
      const responses = await Promise.all([
        fetch('/api/sample/photo'),
        fetch(`/api/examples/${encodeURIComponent(example.id)}/estimate`),
      ]);
      if (responses.some((response) => !response.ok)) throw new Error('Sample unavailable');
      const [photo, document] = await Promise.all(responses.map((response) => response.blob()));
      activeRequest.current = null;
      setResult(null);
      setCompleted([]);
      setValues(example.form);
      setPhotos([new File([photo], 'damage-photo.jpg', { type: photo.type })]);
      setEstimate([new File([document], `${example.id}-estimate.txt`, { type: document.type })]);
      goTo(0);
      examplesDialog.current.close();
      setFocusField('policy_id');
    } catch {
      setExamplesError('This example couldn’t load. Try it again or choose a different example.');
    } finally {
      setSamplePending(false);
    }
  }

  function goTo(target, fromReview = false) {
    setErrors({});
    setMessage('');
    setReturnToReview(fromReview);
    setStep(target);
  }

  function reset() {
    activeRequest.current = null;
    setResult(null);
    setCompleted([]);
    setValues(empty);
    setPhotos([]);
    setEstimate([]);
    goTo(0);
  }

  const hasDraft = !result && (photos.length > 0 || estimate.length > 0 || Object.values(values).some(Boolean));
  const current = steps[step];
  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <div className="brand"><span className="brand-mark"><ShieldCheck size={21} /></span> VeriClaim</div>
          {!pending && <button className="sample-button" type="button" onClick={openExamples} aria-haspopup="dialog">
            Try an example <ChevronDown size={15} />
          </button>}
        </div>
      </header>
      <ExamplePicker dialogRef={examplesDialog} examples={examples} error={examplesError} loading={samplePending}
        hasDraft={hasDraft} onSelect={loadSample} onRetry={fetchExamples} />
      <main className="layout">
        <aside className="intro">
          <h1>Start an <br className="desktop-break" />auto claim</h1>
          <p>Tell us what happened and send the documents for your claim.</p>
          <StepList step={result || pending ? steps.length : step} />
        </aside>

        <div className="content">
        {result ? <Receipt result={result} completed={completed} onRestart={reset} titleRef={titleRef} />
          : pending ? <ClaimProgress completed={completed} titleRef={titleRef} /> : (
          <section className="card" aria-labelledby="step-title">
            <div className="card-header">
              <span className="step-caption">Step {step + 1} of {steps.length}</span>
              <h2 id="step-title" tabIndex={-1} ref={titleRef}>{current.heading}</h2>
              <p>{current.description}</p>
            </div>
            <form onSubmit={submit} noValidate>
              {step === 0 && (
                <fieldset className="form-body" disabled={samplePending}>
                  <Field label="Policy number" name="policy_id" help="You’ll find it on your insurance certificate." error={errors.policy_id}>
                    <input value={values.policy_id} onChange={fieldChange} autoCapitalize="characters" spellCheck={false} maxLength={60} required />
                  </Field>
                  <div className="field-row">
                    <Field label="Incident date" name="incident_date" error={errors.incident_date}>
                      <input type="date" value={values.incident_date} max={dateForInput()} onChange={fieldChange} required />
                    </Field>
                    <Field label="What happened?" name="incident_type" error={errors.incident_type}>
                      <select value={values.incident_type} onChange={fieldChange} required>
                        <option value="">Choose an incident type</option>
                        {Object.entries(incidentTypes).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                      </select>
                    </Field>
                  </div>
                  <Field label="Describe the incident" name="description" help="A few sentences about where it happened and what was damaged are enough." error={errors.description}>
                    <textarea value={values.description} onChange={fieldChange} rows={4} maxLength={1000} required />
                  </Field>
                  <Field label="Previous auto claims (optional)" name="past_claims" help="Enter 0 if you’ve never filed one. Leave it blank if you’re unsure." error={errors.past_claims}>
                    <input value={values.past_claims} onChange={fieldChange} inputMode="numeric" maxLength={3} />
                  </Field>
                </fieldset>
              )}

              {step === 1 && (
                <div className="form-body">
                  <Upload name="photos" label="Damage photos" hint="JPG, PNG, or WebP · Up to 6 photos, 10 MB each" files={photos}
                    error={errors.photos} accept=".jpg,.jpeg,.png,.webp" multiple onPick={(files) => addFiles('photos', files)}
                    onRemove={(index) => removeFile('photos', index)} />
                  <Upload name="estimate" label="Repair estimate" hint="PDF or text file · Up to 10 MB" files={estimate}
                    error={errors.estimate} accept=".pdf,.txt" onPick={(files) => addFiles('estimate', files)}
                    onRemove={(index) => removeFile('estimate', index)} />
                  <Field label="Total on the estimate (€)" name="estimated_amount_eur" help="Enter the full total before any insurance deductible." error={errors.estimated_amount_eur}>
                    <input value={values.estimated_amount_eur} onChange={fieldChange} inputMode="decimal" maxLength={12} required />
                  </Field>
                </div>
              )}

              {step === 2 && (
                <div className="form-body">
                  <section className="summary">
                    <div className="summary-heading">
                      <h3><CalendarDays size={18} /> Incident details</h3>
                      <button type="button" onClick={() => goTo(0, true)} aria-label="Edit incident details">Edit</button>
                    </div>
                    <dl>
                      <div><dt>Policy number</dt><dd>{values.policy_id.trim().toUpperCase()}</dd></div>
                      <div><dt>Incident date</dt><dd>{displayDate(values.incident_date)}</dd></div>
                      <div><dt>Incident type</dt><dd>{incidentTypes[values.incident_type]}</dd></div>
                      <div><dt>Description</dt><dd>{values.description.trim()}</dd></div>
                      {values.past_claims.trim() && <div><dt>Previous claims</dt><dd>{values.past_claims.trim()}</dd></div>}
                    </dl>
                  </section>
                  <section className="summary">
                    <div className="summary-heading">
                      <h3><FileText size={18} /> Your files</h3>
                      <button type="button" onClick={() => goTo(1, true)} aria-label="Edit your files">Edit</button>
                    </div>
                    <dl>
                      <div><dt>Damage photos</dt><dd>{photos.map((file, index) => <span key={index}>{file.name}</span>)}</dd></div>
                      <div><dt>Repair estimate</dt><dd>{estimate[0]?.name}</dd></div>
                      <div><dt>Estimate total</dt><dd>{formatAmount(Number(values.estimated_amount_eur.replace(',', '.')))}</dd></div>
                    </dl>
                  </section>
                </div>
              )}

              {message && <p className="notice error" role="alert">{message}</p>}
              <div className="actions">
                {step > 0 && <button className="secondary" type="button" onClick={() => goTo(step - 1)}>
                  <ArrowLeft size={17} /> Back
                </button>}
                <button className="primary" type="submit" disabled={samplePending}>
                  {step === 2 ? 'Send my claim' : returnToReview ? 'Back to review' : 'Continue'}
                  {step === 2 ? <Send size={17} /> : <ArrowRight size={18} />}
                </button>
              </div>
            </form>
          </section>
        )}
        <p className="demo-note"><LockKeyhole size={15} /> Demo only. Use sample documents. AI checks use a model service.</p>
        </div>
      </main>
    </>
  );
}

createRoot(document.getElementById('root')).render(<App />);
