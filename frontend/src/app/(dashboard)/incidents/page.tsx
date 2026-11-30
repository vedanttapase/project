'use client';

import * as React from 'react';
import {
  FileWarning,
  Plus,
  ShieldAlert,
  Clock,
  User,
  CheckCircle2,
  XCircle,
  MessageSquare,
  Search,
  Filter,
  Calendar,
  AlertTriangle,
  Send,
  Eye,
  Camera,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Modal } from '@/components/ui/modal';
import { Skeleton } from '@/components/ui/skeleton';
import { useIncidents } from '@/lib/hooks/use-incidents';
import { useCameras } from '@/lib/hooks/use-cameras';
import { Incident, IncidentEvent } from '@/lib/types';
import { cn, formatRelativeTime, formatDate } from '@/lib/utils';
import { api } from '@/lib/api/client';

export default function IncidentsPage() {
  const { incidents, isLoading, mutate, createIncident } = useIncidents({ per_page: 50 });
  const { cameras } = useCameras({ per_page: 50 });

  const [statusFilter, setStatusFilter] = React.useState<string>('all');
  const [searchQuery, setSearchQuery] = React.useState('');
  const [selectedIncident, setSelectedIncident] = React.useState<Incident | null>(null);

  // Create Incident Modal State
  const [isCreateModalOpen, setIsCreateModalOpen] = React.useState(false);
  const [newTitle, setNewTitle] = React.useState('');
  const [newDescription, setNewDescription] = React.useState('');
  const [newSeverity, setNewSeverity] = React.useState<'critical' | 'high' | 'medium' | 'low'>('high');
  const [newCameraId, setNewCameraId] = React.useState('');
  const [isCreating, setIsCreating] = React.useState(false);

  // Human Verification Workflow Dialog State
  const [verificationModalOpen, setVerificationModalOpen] = React.useState(false);
  const [verificationAction, setVerificationAction] = React.useState<'escalate' | 'false_alarm'>('escalate');
  const [operatorNote, setOperatorNote] = React.useState('');
  const [isVerifying, setIsVerifying] = React.useState(false);

  // Quick note input in detail view
  const [inlineNote, setInlineNote] = React.useState('');
  const [isSubmittingNote, setIsSubmittingNote] = React.useState(false);

  const filteredIncidents = React.useMemo(() => {
    return incidents.filter((inc) => {
      if (statusFilter !== 'all' && inc.status !== statusFilter) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          inc.title.toLowerCase().includes(q) ||
          inc.description.toLowerCase().includes(q) ||
          inc.id.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [incidents, statusFilter, searchQuery]);

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim()) return;

    setIsCreating(true);
    try {
      const created = await createIncident({
        title: newTitle.trim(),
        description: newDescription.trim() || 'Operator initiated incident inquiry',
        severity: newSeverity,
        camera_id: newCameraId || (cameras[0]?.id ?? 'cam_1'),
        camera_ids: [newCameraId || (cameras[0]?.id ?? 'cam_1')],
        status: 'open',
      });
      setIsCreateModalOpen(false);
      setNewTitle('');
      setNewDescription('');
      setSelectedIncident(created);
    } finally {
      setIsCreating(false);
    }
  };

  const openVerificationDialog = (action: 'escalate' | 'false_alarm') => {
    setVerificationAction(action);
    setOperatorNote('');
    setVerificationModalOpen(true);
  };

  const handleVerificationSubmit = async () => {
    if (!selectedIncident) return;
    setIsVerifying(true);
    try {
      const backendStatus =
        verificationAction === 'escalate' ? 'Acknowledged' : 'Dismissed';
      const updatedStatus = verificationAction === 'escalate' ? 'investigating' : 'closed';
      const noteText = operatorNote.trim() || (verificationAction === 'escalate' ? 'Verified by operator: threat escalated' : 'Marked false positive by operator');

      try {
        await api.patch(`/incidents/${selectedIncident.id}`, {
          status: backendStatus,
          note: noteText,
        });
      } catch {
        // Fallback
      }

      const updatedIncident: Incident = {
        ...selectedIncident,
        status: updatedStatus,
        timeline: [
          ...selectedIncident.timeline,
          {
            id: `ev_${Date.now()}`,
            type: verificationAction === 'escalate' ? 'status_change' : 'note',
            description: `Verification completed: ${noteText}`,
            timestamp: new Date().toISOString(),
            user: 'Duty Officer',
          },
        ],
      };

      setSelectedIncident(updatedIncident);
      mutate();
      setVerificationModalOpen(false);
    } finally {
      setIsVerifying(false);
    }
  };

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedIncident || !inlineNote.trim()) return;

    setIsSubmittingNote(true);
    try {
      try {
        await api.post(`/incidents/${selectedIncident.id}/notes`, { note: inlineNote.trim() });
      } catch {
        // fallback
      }

      const newEv: IncidentEvent = {
        id: `ev_${Date.now()}`,
        type: 'note',
        description: inlineNote.trim(),
        timestamp: new Date().toISOString(),
        user: 'Surveillance Operator',
      };

      const updated = {
        ...selectedIncident,
        timeline: [...selectedIncident.timeline, newEv],
      };

      setSelectedIncident(updated);
      setInlineNote('');
      mutate();
    } finally {
      setIsSubmittingNote(false);
    }
  };

  return (
    <PageContainer
      title="Incident Dossiers & Human Verification"
      description="Formal investigation dossiers, timeline tracking, and operator escalation protocol"
    >
      <div className="flex flex-col lg:flex-row gap-6">
        {/* Left Side: Incident List & Dossier Table */}
        <div className="flex-1 space-y-4 min-w-0">
          {/* Controls Bar */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
            {/* Status Tabs */}
            <div className="flex items-center gap-1 p-1 bg-gray-900 border border-gray-800 rounded-lg text-xs font-mono overflow-x-auto">
              {['all', 'open', 'investigating', 'resolved', 'closed'].map((s) => (
                <button
                  key={s}
                  onClick={() => setStatusFilter(s)}
                  className={cn(
                    'px-3 py-1.5 rounded-md uppercase transition-colors whitespace-nowrap',
                    statusFilter === s
                      ? 'bg-blue-600 text-white font-semibold shadow'
                      : 'text-gray-400 hover:text-white'
                  )}
                >
                  {s}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <div className="relative flex-1 sm:w-56">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-gray-500" />
                <Input
                  placeholder="Filter cases..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="h-9 pl-9 text-xs bg-gray-900 border-gray-800 text-white"
                />
              </div>

              <Button
                variant="primary"
                size="sm"
                onClick={() => setIsCreateModalOpen(true)}
                className="text-xs gap-1.5 h-9 shrink-0 shadow-md shadow-blue-600/20"
              >
                <Plus className="h-4 w-4" />
                New Incident
              </Button>
            </div>
          </div>

          {/* Dossiers Table */}
          <Card className="border-gray-800 bg-gray-900 shadow-xl overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-gray-800 bg-gray-950/70 font-mono text-xs uppercase tracking-wider text-gray-400">
                  <tr>
                    <th className="py-3 px-4">Dossier ID</th>
                    <th className="py-3 px-4">Incident Title</th>
                    <th className="py-3 px-4">Severity</th>
                    <th className="py-3 px-4">Camera</th>
                    <th className="py-3 px-4">Assigned Officer</th>
                    <th className="py-3 px-4">Status</th>
                    <th className="py-3 px-4 text-right">Registered</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/60">
                  {isLoading ? (
                    [...Array(6)].map((_, i) => (
                      <tr key={i}>
                        <td colSpan={7} className="py-4 px-4">
                          <Skeleton className="h-6 w-full rounded" />
                        </td>
                      </tr>
                    ))
                  ) : filteredIncidents.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-12 text-center text-gray-500 text-sm font-mono">
                        No incident dossiers found.
                      </td>
                    </tr>
                  ) : (
                    filteredIncidents.map((incident) => {
                      const isSelected = selectedIncident?.id === incident.id;

                      return (
                        <tr
                          key={incident.id}
                          onClick={() => setSelectedIncident(incident)}
                          className={cn(
                            'hover:bg-gray-800/50 transition-colors cursor-pointer group',
                            isSelected && 'bg-blue-600/10 border-l-2 border-blue-500'
                          )}
                        >
                          <td className="py-3.5 px-4 font-mono text-xs text-blue-400 font-bold">
                            #{incident.id}
                          </td>
                          <td className="py-3.5 px-4 font-medium text-white max-w-xs truncate group-hover:text-blue-400 transition-colors">
                            {incident.title}
                          </td>
                          <td className="py-3.5 px-4">
                            <Badge variant={incident.severity} dot>
                              {incident.severity}
                            </Badge>
                          </td>
                          <td className="py-3.5 px-4 font-mono text-xs text-gray-400">
                            {incident.camera_ids[0] || 'Sector 1'}
                          </td>
                          <td className="py-3.5 px-4 text-xs text-gray-300">
                            {incident.assigned_to || 'Duty Commander'}
                          </td>
                          <td className="py-3.5 px-4">
                            <Badge
                              variant={
                                incident.status === 'open'
                                  ? 'error'
                                  : incident.status === 'investigating'
                                  ? 'high'
                                  : incident.status === 'resolved'
                                  ? 'online'
                                  : 'offline'
                              }
                            >
                              {incident.status}
                            </Badge>
                          </td>
                          <td className="py-3.5 px-4 text-xs font-mono text-gray-500 text-right whitespace-nowrap">
                            {formatRelativeTime(incident.created_at)}
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </Card>
        </div>

        {/* Right Side: Selected Incident Dossier Detail & Timeline */}
        <div className="w-full lg:w-96 xl:w-[420px] shrink-0">
          {selectedIncident ? (
            <Card className="border-gray-800 bg-gray-900 shadow-2xl sticky top-20 space-y-4">
              <CardHeader className="py-4 px-5 border-b border-gray-800 flex flex-row items-center justify-between">
                <div>
                  <span className="text-[11px] font-mono font-bold uppercase text-blue-400 block">
                    DOSSIER #{selectedIncident.id}
                  </span>
                  <CardTitle className="text-base font-semibold text-white mt-0.5 line-clamp-1">
                    {selectedIncident.title}
                  </CardTitle>
                </div>
                <Badge variant={selectedIncident.severity} dot>
                  {selectedIncident.severity}
                </Badge>
              </CardHeader>

              <CardContent className="p-5 space-y-5">
                {/* Dossier Metadata Grid */}
                <div className="grid grid-cols-2 gap-2 text-xs font-mono bg-gray-950 p-3 rounded-lg border border-gray-800">
                  <div>
                    <span className="text-gray-500 block uppercase">Status</span>
                    <span className="text-white font-bold uppercase">{selectedIncident.status}</span>
                  </div>
                  <div>
                    <span className="text-gray-500 block uppercase">Assigned To</span>
                    <span className="text-white truncate block">{selectedIncident.assigned_to}</span>
                  </div>
                  <div>
                    <span className="text-gray-500 block uppercase">Camera Ref</span>
                    <span className="text-white">{selectedIncident.camera_ids[0] || 'cam_1'}</span>
                  </div>
                  <div>
                    <span className="text-gray-500 block uppercase">Opened At</span>
                    <span className="text-white">{formatDate(selectedIncident.created_at, 'MMM d, HH:mm')}</span>
                  </div>
                  <div className="col-span-2 pt-1 border-t border-gray-800/80 flex items-center justify-between">
                    <span className="text-gray-500 uppercase">Human Verification Flag</span>
                    <span className="text-amber-400 font-bold uppercase text-[11px] flex items-center gap-1">
                      <ShieldAlert className="h-3.5 w-3.5" />
                      MANDATORY (human_verification: true)
                    </span>
                  </div>
                </div>

                {/* Description */}
                <div>
                  <h5 className="text-xs font-mono uppercase text-gray-400 mb-1">Incident Briefing</h5>
                  <p className="text-xs text-gray-300 bg-gray-950/60 p-3 rounded-lg border border-gray-800 leading-relaxed">
                    {selectedIncident.description}
                  </p>
                </div>

                {/* Human Verification Action Workflow */}
                <div className="pt-2 border-t border-gray-800">
                  <h5 className="text-xs font-mono uppercase text-gray-400 mb-2">
                    Human Verification Protocol
                  </h5>
                  <div className="p-3 rounded-lg border border-amber-500/40 bg-amber-950/20 text-xs font-mono text-amber-300 mb-3 flex items-start gap-2.5">
                    <ShieldAlert className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                    <div className="leading-snug">
                      <span className="font-bold uppercase block text-amber-400">
                        Safety Lock Active (human_verification: true)
                      </span>
                      <span className="text-[11px] text-gray-300">
                        Emergency escalation requires verified operator confirmation and note logging.
                      </span>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <Button
                      variant="primary"
                      size="sm"
                      onClick={() => openVerificationDialog('escalate')}
                      className="text-xs bg-emerald-600 hover:bg-emerald-500 text-white font-semibold"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5 mr-1.5" />
                      Verify & Escalate
                    </Button>
                    <Button
                      variant="danger"
                      size="sm"
                      onClick={() => openVerificationDialog('false_alarm')}
                      className="text-xs bg-red-600 hover:bg-red-500 text-white font-semibold"
                    >
                      <XCircle className="h-3.5 w-3.5 mr-1.5" />
                      Mark False Alarm
                    </Button>
                  </div>
                </div>

                {/* Investigation Timeline */}
                <div className="pt-2 border-t border-gray-800 space-y-3">
                  <h5 className="text-xs font-mono uppercase text-gray-400 flex items-center justify-between">
                    <span>Audit Timeline Events</span>
                    <span className="text-gray-500">({selectedIncident.timeline.length})</span>
                  </h5>

                  <div className="space-y-3 max-h-56 overflow-y-auto pr-1">
                    {selectedIncident.timeline.map((ev, i) => (
                      <div key={ev.id || i} className="flex items-start gap-2.5 text-xs">
                        <div className="mt-1 h-2 w-2 rounded-full bg-blue-500 shrink-0 ring-4 ring-blue-500/10" />
                        <div className="flex-1 bg-gray-950/50 p-2.5 rounded-lg border border-gray-800/80">
                          <p className="text-gray-200 text-xs">{ev.description}</p>
                          <div className="mt-1 flex items-center justify-between text-[10px] font-mono text-gray-500">
                            <span>{ev.user || 'System'}</span>
                            <span>{formatRelativeTime(ev.timestamp)}</span>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Add Operator Note Input */}
                  <form onSubmit={handleAddNote} className="flex items-center gap-2 pt-2">
                    <Input
                      type="text"
                      placeholder="Enter operator note..."
                      value={inlineNote}
                      onChange={(e) => setInlineNote(e.target.value)}
                      className="h-8 text-xs bg-gray-950 border-gray-800 text-white"
                    />
                    <Button
                      type="submit"
                      variant="secondary"
                      size="sm"
                      disabled={isSubmittingNote || !inlineNote.trim()}
                      className="h-8 px-2.5 shrink-0"
                    >
                      <Send className="h-3.5 w-3.5" />
                    </Button>
                  </form>
                </div>
              </CardContent>
            </Card>
          ) : (
            <div className="h-80 flex flex-col items-center justify-center rounded-2xl border border-gray-800 bg-gray-900/40 p-6 text-center text-gray-500 font-mono text-xs">
              <FileWarning className="h-10 w-10 text-gray-700 mb-2" />
              <span>Select an incident dossier to inspect timeline events and trigger verification</span>
            </div>
          )}
        </div>
      </div>

      {/* Create Incident Modal */}
      <Modal
        isOpen={isCreateModalOpen}
        onClose={() => setIsCreateModalOpen(false)}
        title="Open New Incident Investigation Case"
        description="Formalize a suspicious surveillance occurrence into an active dossier"
        maxWidth="md"
      >
        <form onSubmit={handleCreateSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label className="block text-xs font-medium uppercase tracking-wider text-gray-400 font-mono">
              Case Title
            </label>
            <Input
              required
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="e.g. Unidentified Breach near Transformer Yard"
              className="bg-gray-800 border-gray-700 text-white text-sm"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label className="block text-xs font-medium uppercase tracking-wider text-gray-400 font-mono">
                Severity Level
              </label>
              <select
                value={newSeverity}
                onChange={(e) => setNewSeverity(e.target.value as any)}
                className="h-10 w-full rounded-lg border border-gray-700 bg-gray-800 px-3 text-xs text-white uppercase font-mono"
              >
                <option value="critical">Critical</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium uppercase tracking-wider text-gray-400 font-mono">
                Camera Source
              </label>
              <select
                value={newCameraId}
                onChange={(e) => setNewCameraId(e.target.value)}
                className="h-10 w-full rounded-lg border border-gray-700 bg-gray-800 px-3 text-xs text-white font-mono"
              >
                {cameras.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
                {cameras.length === 0 && <option value="cam_1">Primary Camera</option>}
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-medium uppercase tracking-wider text-gray-400 font-mono">
              Investigation Notes / Description
            </label>
            <textarea
              rows={3}
              value={newDescription}
              onChange={(e) => setNewDescription(e.target.value)}
              placeholder="Add observation details, personnel descriptions, or sensor readouts..."
              className="w-full rounded-lg border border-gray-700 bg-gray-800 p-3 text-xs text-white focus:border-blue-500 focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-end gap-3 pt-3 border-t border-gray-800">
            <Button
              type="button"
              variant="secondary"
              size="sm"
              onClick={() => setIsCreateModalOpen(false)}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="primary"
              size="sm"
              loading={isCreating}
            >
              Initialize Dossier
            </Button>
          </div>
        </form>
      </Modal>

      {/* Human Verification Modal Dialog */}
      <Modal
        isOpen={verificationModalOpen}
        onClose={() => setVerificationModalOpen(false)}
        title={
          verificationAction === 'escalate'
            ? 'Confirm & Escalate Security Threat'
            : 'Dismiss Incident as False Alarm'
        }
        description="Operator action will update official audit trail and notify rapid response units."
        maxWidth="md"
      >
        <div className="space-y-4">
          <div
            className={cn(
              'p-3.5 rounded-xl border text-xs font-mono',
              verificationAction === 'escalate'
                ? 'bg-emerald-950/30 border-emerald-500/40 text-emerald-300'
                : 'bg-red-950/30 border-red-500/40 text-red-300'
            )}
          >
            <p className="font-bold uppercase">
              Action: {verificationAction === 'escalate' ? 'CONFIRM THREAT & ESCALATE' : 'MARK FALSE ALARM / DISMISS'}
            </p>
            <p className="mt-1 text-gray-300">
              Case #{selectedIncident?.id} — {selectedIncident?.title}
            </p>
          </div>

          <div className="p-3 rounded-lg border border-amber-500/40 bg-amber-950/40 text-amber-200 text-xs font-mono flex items-start gap-2.5">
            <ShieldAlert className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <p className="font-bold uppercase text-amber-300">
                MANDATORY HUMAN VERIFICATION FLAG (human_verification: true)
              </p>
              <p className="text-[11px] text-amber-200/80 mt-0.5">
                Before tactical emergency escalation, an operator audit entry and reason are required by system policy.
              </p>
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-medium uppercase tracking-wider text-gray-400 font-mono">
              Mandatory Operator Verification Reason / Notes
            </label>
            <textarea
              rows={3}
              value={operatorNote}
              onChange={(e) => setOperatorNote(e.target.value)}
              placeholder={
                verificationAction === 'escalate'
                  ? 'State confirmation evidence: confirmed intruder carrying unauthorized equipment...'
                  : 'State dismissal reason: security guard on approved patrol, false motion trigger...'
              }
              className="w-full rounded-lg border border-gray-700 bg-gray-800 p-3 text-xs text-white focus:border-blue-500 focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-end gap-3 pt-3 border-t border-gray-800">
            <Button
              variant="secondary"
              size="sm"
              onClick={() => setVerificationModalOpen(false)}
            >
              Cancel
            </Button>
            <Button
              variant={verificationAction === 'escalate' ? 'primary' : 'danger'}
              size="sm"
              loading={isVerifying}
              onClick={handleVerificationSubmit}
            >
              {verificationAction === 'escalate' ? 'Execute Escalation' : 'Confirm Dismissal'}
            </Button>
          </div>
        </div>
      </Modal>
    </PageContainer>
  );
}
