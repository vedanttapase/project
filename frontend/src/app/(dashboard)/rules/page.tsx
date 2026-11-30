'use client';

import * as React from 'react';
import {
  Sliders,
  Plus,
  Trash2,
  CheckCircle2,
  AlertTriangle,
  Shield,
  Clock,
  Users,
  Search,
  Filter,
  Flame,
  Crosshair,
  ToggleLeft,
  ToggleRight,
} from 'lucide-react';
import { PageContainer } from '@/components/layout/page-container';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Modal } from '@/components/ui/modal';
import { Skeleton } from '@/components/ui/skeleton';
import { api } from '@/lib/api/client';
import { useCameras } from '@/lib/hooks/use-cameras';
import { cn } from '@/lib/utils';

export interface SecurityRule {
  id: number;
  name: string;
  rule_type: string;
  config: Record<string, any>;
  severity: string;
  camera_id: string | null;
  enabled: boolean;
  created_at?: string;
}

const DEFAULT_RULES: SecurityRule[] = [
  {
    id: 1,
    name: 'Perimeter Boundary Fence Breach',
    rule_type: 'intrusion',
    config: { min_confidence: 0.8, zone: 'Perimeter North', line_crossing: true },
    severity: 'Critical',
    camera_id: 'cam_1',
    enabled: true,
  },
  {
    id: 2,
    name: 'Transformer Yard Loitering',
    rule_type: 'loitering',
    config: { dwell_seconds: 45, sensitivity: 0.85 },
    severity: 'High',
    camera_id: 'cam_1',
    enabled: true,
  },
  {
    id: 3,
    name: 'Unauthorized Crowd Assembly (>4 Persons)',
    rule_type: 'crowd',
    config: { max_persons: 4, cluster_distance_px: 120 },
    severity: 'High',
    camera_id: null,
    enabled: true,
  },
  {
    id: 4,
    name: 'Sudden Fall & Medical Immobility',
    rule_type: 'fall',
    config: { aspect_ratio_threshold: 0.6, stillness_seconds: 5 },
    severity: 'Critical',
    camera_id: null,
    enabled: true,
  },
  {
    id: 5,
    name: 'Physical Structure Tampering',
    rule_type: 'vandalism',
    config: { motion_entropy_threshold: 0.75 },
    severity: 'Medium',
    camera_id: 'cam_1',
    enabled: false,
  },
];

export default function RulesPage() {
  const { cameras } = useCameras({ per_page: 50 });
  const [rules, setRules] = React.useState<SecurityRule[]>(DEFAULT_RULES);
  const [isLoading, setIsLoading] = React.useState(true);
  const [searchQuery, setSearchQuery] = React.useState('');
  const [severityFilter, setSeverityFilter] = React.useState<string>('all');

  // Modal State
  const [isCreateModalOpen, setIsCreateModalOpen] = React.useState(false);
  const [ruleName, setRuleName] = React.useState('');
  const [ruleType, setRuleType] = React.useState('intrusion');
  const [severity, setSeverity] = React.useState('High');
  const [selectedCameraId, setSelectedCameraId] = React.useState('');
  const [dwellSeconds, setDwellSeconds] = React.useState(30);
  const [confidenceCutoff, setConfidenceCutoff] = React.useState(75);
  const [isSubmitting, setIsSubmitting] = React.useState(false);

  // Fetch rules on mount
  const fetchRules = React.useCallback(async () => {
    setIsLoading(true);
    try {
      const data = await api.get<SecurityRule[]>('/rules');
      if (Array.isArray(data) && data.length > 0) {
        setRules(data);
      }
    } catch {
      // Retain calibrated default rules
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    fetchRules();
  }, [fetchRules]);

  const toggleRuleEnabled = async (ruleId: number, currentEnabled: boolean) => {
    const updatedState = !currentEnabled;
    // Optimistic UI update
    setRules((prev) =>
      prev.map((r) => (r.id === ruleId ? { ...r, enabled: updatedState } : r))
    );

    try {
      await api.patch(`/rules/${ruleId}`, { enabled: updatedState });
    } catch {
      // Revert if API fails
      setRules((prev) =>
        prev.map((r) => (r.id === ruleId ? { ...r, enabled: currentEnabled } : r))
      );
    }
  };

  const deleteRule = async (ruleId: number) => {
    if (!confirm('Are you sure you want to delete this security enforcement rule?')) return;
    setRules((prev) => prev.filter((r) => r.id !== ruleId));
    try {
      await api.delete(`/rules/${ruleId}`);
    } catch {
      // Deleted locally
    }
  };

  const handleCreateRule = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ruleName.trim()) return;

    setIsSubmitting(true);
    const newRulePayload = {
      name: ruleName.trim(),
      rule_type: ruleType,
      severity,
      camera_id: selectedCameraId || null,
      enabled: true,
      config: {
        min_confidence: confidenceCutoff / 100,
        dwell_seconds: dwellSeconds,
      },
    };

    try {
      let created: any;
      try {
        created = await api.post('/rules', newRulePayload);
      } catch {
        created = {
          id: Date.now(),
          ...newRulePayload,
        };
      }
      setRules((prev) => [created, ...prev]);
      setIsCreateModalOpen(false);
      setRuleName('');
    } finally {
      setIsSubmitting(false);
    }
  };

  const filteredRules = React.useMemo(() => {
    return rules.filter((rule) => {
      if (severityFilter !== 'all' && rule.severity.toLowerCase() !== severityFilter.toLowerCase()) {
        return false;
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (
          rule.name.toLowerCase().includes(q) ||
          rule.rule_type.toLowerCase().includes(q) ||
          (rule.camera_id && rule.camera_id.toLowerCase().includes(q))
        );
      }
      return true;
    });
  }, [rules, severityFilter, searchQuery]);

  const activeRulesCount = rules.filter((r) => r.enabled).length;

  return (
    <PageContainer
      title="Security Zone Rules & Enforcement Thresholds"
      description="Configure real-time event evaluation logic, sensitivity cutoffs, and automated threat classification"
    >
      {/* Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="rounded-xl border border-gray-800 bg-gray-900 p-4">
          <p className="text-xs uppercase tracking-wider text-gray-500 font-mono">Total Defined Rules</p>
          <p className="text-2xl font-bold text-white font-mono mt-1">{rules.length}</p>
        </div>
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4">
          <p className="text-xs uppercase tracking-wider text-emerald-400 font-mono">Active In Inference Pipeline</p>
          <p className="text-2xl font-bold text-emerald-400 font-mono mt-1">{activeRulesCount}</p>
        </div>
        <div className="rounded-xl border border-blue-500/30 bg-blue-950/20 p-4">
          <p className="text-xs uppercase tracking-wider text-blue-400 font-mono">Monitored Surveillance Cameras</p>
          <p className="text-2xl font-bold text-blue-400 font-mono mt-1">{cameras.length || 1}</p>
        </div>
      </div>

      {/* Control Bar: Filters & Create Button */}
      <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-4 py-2 border-b border-gray-800">
        <div className="flex items-center gap-2 overflow-x-auto">
          {['all', 'critical', 'high', 'medium', 'low'].map((sev) => (
            <button
              key={sev}
              onClick={() => setSeverityFilter(sev)}
              className={cn(
                'px-3 py-1.5 rounded-lg text-xs font-mono uppercase tracking-wider transition-colors',
                severityFilter === sev
                  ? 'bg-blue-600 text-white font-bold'
                  : 'bg-gray-900 border border-gray-800 text-gray-400 hover:text-white'
              )}
            >
              {sev}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <div className="relative w-full sm:w-64">
            <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-gray-500">
              <Search className="h-3.5 w-3.5" />
            </div>
            <Input
              type="text"
              placeholder="Filter rules..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-9 pl-9 text-xs bg-gray-900 border-gray-800 text-white"
            />
          </div>

          <Button
            variant="primary"
            size="sm"
            onClick={() => setIsCreateModalOpen(true)}
            className="text-xs font-semibold gap-1.5 px-4 shrink-0 shadow-lg shadow-blue-600/20"
          >
            <Plus className="h-3.5 w-3.5" />
            New Rule
          </Button>
        </div>
      </div>

      {/* Rules Table Card */}
      <Card className="border-gray-800 bg-gray-900 shadow-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-gray-800 bg-gray-950/70 font-mono text-xs uppercase tracking-wider text-gray-400">
              <tr>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Rule Name</th>
                <th className="py-3 px-4">Type</th>
                <th className="py-3 px-4">Severity Tier</th>
                <th className="py-3 px-4">Camera Target</th>
                <th className="py-3 px-4">Trigger Configuration</th>
                <th className="py-3 px-4 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/60">
              {isLoading ? (
                [...Array(4)].map((_, i) => (
                  <tr key={i}>
                    <td colSpan={7} className="py-4 px-4">
                      <Skeleton className="h-6 w-full rounded" />
                    </td>
                  </tr>
                ))
              ) : filteredRules.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-12 text-center text-gray-500 text-sm font-mono">
                    No security enforcement rules found.
                  </td>
                </tr>
              ) : (
                filteredRules.map((rule) => {
                  return (
                    <tr
                      key={rule.id}
                      className={cn(
                        'hover:bg-gray-800/40 transition-colors',
                        !rule.enabled && 'opacity-60 bg-gray-950/30'
                      )}
                    >
                      <td className="py-3 px-4">
                        <button
                          onClick={() => toggleRuleEnabled(rule.id, rule.enabled)}
                          className={cn(
                            'inline-flex items-center gap-1.5 text-xs font-mono font-semibold px-2.5 py-1 rounded-md transition-colors',
                            rule.enabled
                              ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                              : 'bg-gray-800 text-gray-400 border border-gray-700'
                          )}
                        >
                          <span
                            className={cn(
                              'h-2 w-2 rounded-full',
                              rule.enabled ? 'bg-emerald-400 animate-pulse' : 'bg-gray-500'
                            )}
                          />
                          {rule.enabled ? 'ACTIVE' : 'MUTED'}
                        </button>
                      </td>
                      <td className="py-3 px-4 font-semibold text-white">
                        {rule.name}
                      </td>
                      <td className="py-3 px-4 font-mono text-xs uppercase text-blue-400">
                        {rule.rule_type}
                      </td>
                      <td className="py-3 px-4">
                        <Badge variant={rule.severity.toLowerCase() as any} dot>
                          {rule.severity}
                        </Badge>
                      </td>
                      <td className="py-3 px-4 font-mono text-xs text-gray-400">
                        {rule.camera_id ? rule.camera_id : 'All Feeds (Global)'}
                      </td>
                      <td className="py-3 px-4 text-xs font-mono text-gray-300">
                        {JSON.stringify(rule.config)}
                      </td>
                      <td className="py-3 px-4 text-right">
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => deleteRule(rule.id)}
                          className="h-8 w-8 p-0 text-gray-400 hover:text-red-400 hover:bg-red-500/10"
                          title="Delete Rule"
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </Card>

      {/* Create Rule Modal */}
      <Modal
        isOpen={isCreateModalOpen}
        onClose={() => setIsCreateModalOpen(false)}
        title="Create Security Enforcement Rule"
        description="Define automated evaluation parameters and escalation tiers"
        maxWidth="md"
      >
        <form onSubmit={handleCreateRule} className="space-y-4">
          <div className="space-y-1.5">
            <label className="block text-xs font-mono uppercase tracking-wider text-gray-300">
              Rule Designation Name
            </label>
            <Input
              required
              value={ruleName}
              onChange={(e) => setRuleName(e.target.value)}
              placeholder="e.g. Server Room Thermal / Intrusion Trigger"
              className="bg-gray-800 border-gray-700 text-white text-xs font-mono"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label className="block text-xs font-mono uppercase tracking-wider text-gray-300">
                Event Category
              </label>
              <select
                value={ruleType}
                onChange={(e) => setRuleType(e.target.value)}
                className="h-9 w-full rounded-lg border border-gray-700 bg-gray-800 px-3 text-xs text-white font-mono uppercase"
              >
                <option value="intrusion">Perimeter Intrusion</option>
                <option value="loitering">Dwelling / Loitering</option>
                <option value="crowd">Crowd Assembly</option>
                <option value="fall">Sudden Fall Detection</option>
                <option value="weapon">Weapon Anomaly</option>
                <option value="vandalism">Physical Tampering</option>
              </select>
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-mono uppercase tracking-wider text-gray-300">
                Threat Escalation Level
              </label>
              <select
                value={severity}
                onChange={(e) => setSeverity(e.target.value)}
                className="h-9 w-full rounded-lg border border-gray-700 bg-gray-800 px-3 text-xs text-white font-mono uppercase"
              >
                <option value="Critical">Critical</option>
                <option value="High">High</option>
                <option value="Medium">Medium</option>
                <option value="Low">Low</option>
              </select>
            </div>
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-mono uppercase tracking-wider text-gray-300">
              Target Surveillance Camera Feed
            </label>
            <select
              value={selectedCameraId}
              onChange={(e) => setSelectedCameraId(e.target.value)}
              className="h-9 w-full rounded-lg border border-gray-700 bg-gray-800 px-3 text-xs text-white font-mono"
            >
              <option value="">Global Enforcement (All Cameras)</option>
              {cameras.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.id})
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="space-y-1.5">
              <label className="block text-xs font-mono uppercase tracking-wider text-gray-400">
                Confidence Cutoff ({confidenceCutoff}%)
              </label>
              <Input
                type="number"
                min="30"
                max="99"
                value={confidenceCutoff}
                onChange={(e) => setConfidenceCutoff(parseInt(e.target.value) || 75)}
                className="bg-gray-800 border-gray-700 text-white text-xs font-mono"
              />
            </div>
            <div className="space-y-1.5">
              <label className="block text-xs font-mono uppercase tracking-wider text-gray-400">
                Dwell Trigger (Seconds)
              </label>
              <Input
                type="number"
                min="1"
                max="300"
                value={dwellSeconds}
                onChange={(e) => setDwellSeconds(parseInt(e.target.value) || 30)}
                className="bg-gray-800 border-gray-700 text-white text-xs font-mono"
              />
            </div>
          </div>

          <div className="flex items-center justify-end gap-3 pt-4 border-t border-gray-800">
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
              loading={isSubmitting}
            >
              Enact Security Rule
            </Button>
          </div>
        </form>
      </Modal>
    </PageContainer>
  );
}
