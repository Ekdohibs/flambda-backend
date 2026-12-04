(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of FlambdaReaperTypesScheduleRebuildSpec.v. Nothing here
   needs review.

   The sections on subkinds of FlambdaReaperTypesProofs.v
   ([Subkinds_sound], [Subkinds_rebuilt], [Subkinds_rel]) and
   [subkinds_of_context_sound_all_closed] read of the solution only that
   it is closed, which they take. The statements of the reaper with
   types are proved here as those of FlambdaReaperTypesProofs.v,
   closedness read off [check_closed], which they take, and the
   rewriting of subkinds off [schedule_solution]. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs FlambdaReaperScheduleSpec
  FlambdaReaperTypesScheduleRebuildSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs FlambdaSubkindProofs
  FlambdaSemanticsProofs FlambdaReaperFlowProofs FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesHeapProofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaReaperUnboxingRefinesReachProofs
  FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesOver2Proofs
  FlambdaReaperUnboxingRefinesReach3Proofs FlambdaReaperLocalFieldsProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs.
Import ListNotations.

Theorem schedule_rewrite_kind_with_subkind_sound :
  schedule_rewrite_kind_with_subkind_sound_statement.
Proof.
  intros is_local F T sets statics statics' x [nb sk] v v' Hsched Hlocal
    Halloc Hst Hv Hat.
  pose proof (check_closed_sound is_local F T (proj2 Hsched)) as Hc.
  apply (subkind_sound_at is_local F T sets statics statics' Hc Hlocal
           (rebuilt_value (graph_of_facts F) (solution_of_tables T)))
    with (v := v);
    [ exact (rebuilt_value_kind (graph_of_facts F) (solution_of_tables T))
    | exact (rebuilt_null F T)
    | exact (rebuilt_const F T)
    | exact (any_usage_not_poison is_local F T Hc Hlocal)
    | intros s n v'' Hs; exact Hs
    | | | | | | exact Hv | exact Hat ].
  - intros tag fields n v'' (a & fields' & Hmay & Hhs & -> & Hfr).
    exists a, fields'.
    split; [ exact Hmay | split; [ exact Hhs | split; [ reflexivity | ] ] ].
    exact (field_rebuilt_R F T a 0 fields fields' Hfr).
  - intros c n v'' Hb. exact Hb.
  - intros s allocated Hl. exact (proj1 (Halloc s allocated Hl)).
  - intros s c Hl Hhu. exact (Hst s _ Hl Hhu).
  - intros s tag fields Hl Hhu.
    destruct (Hst s _ Hl Hhu) as (fields' & Hfound & Hfr).
    exists fields'. split; [ exact Hfound | ].
    exact (field_rebuilt_R F T _ 0 fields fields' Hfr).
Qed.

(* ======================================================================== *)
(* The reaper with types                                                    *)
(* ======================================================================== *)

Theorem schedule_with_types_refines_local :
  schedule_with_types_refines_local_statement.
Proof.
  intros flag is_local u e T sets b Hsched Hlocal Hfrag Hcf Hwf Hdist
    Hexits Hcheck Hlrs Hcheck_exact.
  exact (RP.rebuild_with_refines_local flag is_local u e T b _ Hlocal Hfrag
           Hcf Hwf Hexits Hcheck Hlrs Hcheck_exact
           (subkinds_of_context_sound_all_closed is_local _ T sets _ _
              (check_closed_sound is_local _ _ Hcheck) Hlocal
              (check_field_used_exact_sound is_local _ _ Hcheck_exact))
           (subkinds_of_context_deps _ _ _)
           (subkinds_of_context_conts _ _ _ Hdist)).
Qed.

Theorem schedule_with_types_refines_up_to_heap_local :
  schedule_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T sets b Hsched Hlocal Hfrag Hdc Hrk Hwf Hdist
    Hexits Hcheck Hlrs Hcheck_exact.
  exact (RP.rebuild_with_refines_up_to_heap_local flag is_local u e T b _
           Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs Hcheck_exact
           (subkinds_of_context_sound_all_closed is_local _ T sets _ _
              (check_closed_sound is_local _ _ Hcheck) Hlocal
              (check_field_used_exact_sound is_local _ _ Hcheck_exact))
           (subkinds_of_context_deps _ _ _)
           (subkinds_of_context_conts _ _ _ Hdist)).
Qed.

Theorem schedule_cc_with_types_refines_up_to_heap_local :
  schedule_cc_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T sets cannot_change b Hsched Hlocal Hfrag Hdc Hrk
    Hwf Hdist Hexits Hcheck Hlrs Hcheck_exact Hccc Hwid.
  pose proof (CCP.traverse_witness_code_ids flag u e) as Hcid.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  destruct (CCP.check_cc_closed_sound _ _ _ Hccc) as (ccw & Hcl).
  exact (RP.exits_rel_heap _ false _ _
           (RP.rebuild_cc_with_refines_checked_local true false flag is_local
              u e T (fun n => mem_node n cannot_change) ccw b _ Hlocal Hfrag
              (proj1 (RP.any_kind_arguments_checked
                        (FlambdaReaperFlowSpec.unit_codes e)) e Hdc)
              Hkinded Hwf Hexits Hcheck Hlrs Hcheck_exact
              (subkinds_of_context_sound_all_closed is_local _ T sets _ _
                 (check_closed_sound is_local _ _ Hcheck) Hlocal
                 (check_field_used_exact_sound is_local _ _ Hcheck_exact))
              (subkinds_of_context_deps _ _ _)
              (subkinds_of_context_conts _ _ _ Hdist) Hrk Hcl
              (CCP.check_apply_widgets_sound _ _ Hwid)
              (CCP.check_witness_code_ids_sound _ Hcid))).
Qed.

(* The rebuild with types refines the unit up to observation, as the
   rebuild without types does
   (FlambdaReaperRebuildProofs.rebuild_refines_observably_local). *)
Lemma schedule_with_types_refines_observably_local
    (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (sets : list set_of_closures) (b : bool) :
  schedule_solution is_local (traverse_unit flag u e) T ->
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
  FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
  FlambdaReaperRebuildSpec.exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_local_reads_used is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  FlambdaReaperRebuildSpec.program_refines_observably e
    (rebuild_unit_with_types_from_tables is_local (traverse_unit flag u e) T
       sets (FlambdaReaperCallingConventions.unit_code_deps flag u e) b e).
Proof.
  intros Hsched Hlocal Hfrag Hdc Hrk Hwf Hdist Hexits Hcheck Hlrs
    Hcheck_exact.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  exact (proj1 (RP.exits_rel_flow false _ _
                  (RP.rebuild_with_refines_checked_local false false flag
                     is_local u e T b _ Hlocal Hfrag
                     (proj1 (RP.any_kind_arguments_checked
                               (FlambdaReaperFlowSpec.unit_codes e)) e Hdc)
                     Hkinded Hwf Hexits Hcheck Hlrs Hcheck_exact
                     (subkinds_of_context_sound_all_closed is_local _ T sets _ _
                        (check_closed_sound is_local _ _ Hcheck) Hlocal
                        (check_field_used_exact_sound is_local _ _
                           Hcheck_exact))
                     (subkinds_of_context_deps _ _ _)
                     (subkinds_of_context_conts _ _ _ Hdist)
                     (fun _ => Hrk)))).
Qed.

Theorem schedule_unbox_with_types_refines_observably_local :
  schedule_unbox_with_types_refines_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
    Hlrs Hexact Hlocal Hcheck.
  apply (URP.refines_observably_refines _
           (State (rebuild_unit_with_types_from_tables is_local
                     (traverse_unit flag u e) T []
                     (FlambdaReaperCallingConventions.unit_code_deps flag u
                        e)
                     b e)
              [] [] empty_static_env empty_heap no_reads)).
  - exact (schedule_with_types_refines_observably_local flag is_local u e T []
             b Hsched Hlocal_slots Hfragment
             (RP.static_constants_any_kind_arguments _ e Hstatic)
             Hkinded Hwell_formed Hdist Hone Hclosed Hlrs Hexact).
  - exact (rebuild_unbox_with_types_refines_rebuild flag is_local u e T
             cannot_change
             (FlambdaReaperCallingConventions.unit_code_deps flag u e)
             dominated to_unbox b Hlocal_slots Hfragment Hclosed Hlocal
             Hcheck).
Qed.

Theorem schedule_unbox_with_types_refines_observably :
  schedule_unbox_with_types_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hprojections Hfragment Hstatic Hkinded Hwell_formed Hdist
    Hone Hclosed Hexact Hlocal Hcheck.
  exact (schedule_unbox_with_types_refines_observably_local flag is_local u e
           T cannot_change dominated to_unbox b Hsched Hlocal_slots
           Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hlocal_slots Hprojections)
           Hexact Hlocal Hcheck).
Qed.

Theorem schedule_unbox_with_types_refines_up_to_heap_local :
  schedule_unbox_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
    Hlrs Hexact Hlocal Hcheck.
  apply (URHP.refines_up_to_heap_refines _
           (State (rebuild_unit_with_types_from_tables is_local
                     (traverse_unit flag u e) T []
                     (FlambdaReaperCallingConventions.unit_code_deps flag u
                        e)
                     b e)
              [] [] empty_static_env empty_heap no_reads)).
  - exact (schedule_with_types_refines_up_to_heap_local flag is_local u e T []
             b Hsched Hlocal_slots Hfragment
             (RP.static_constants_any_kind_arguments _ e Hstatic)
             Hkinded Hwell_formed Hdist Hone Hclosed Hlrs Hexact).
  - exact (rebuild_unbox_with_types_refines_rebuild_heap flag is_local u e T
             cannot_change
             (FlambdaReaperCallingConventions.unit_code_deps flag u e)
             dominated to_unbox b Hlocal_slots Hfragment Hclosed Hlocal
             Hcheck).
Qed.

Theorem schedule_unbox_with_types_refines_up_to_heap :
  schedule_unbox_with_types_refines_up_to_heap_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b Hsched
    Hlocal_slots Hprojections Hfragment Hstatic Hkinded Hwell_formed Hdist
    Hone Hclosed Hexact Hlocal Hcheck.
  exact (schedule_unbox_with_types_refines_up_to_heap_local flag is_local u e
           T cannot_change dominated to_unbox b Hsched Hlocal_slots
           Hfragment Hstatic Hkinded Hwell_formed Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hlocal_slots Hprojections)
           Hexact Hlocal Hcheck).
Qed.

(* The rebuild with types and changes of calling convention refines the
   unit up to observation, as the rebuild without types does
   (FlambdaReaperCallingConventionsProofs.rebuild_cc_refines_observably_local).
   *)
Lemma schedule_cc_with_types_refines_observably_local
    (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (sets : list set_of_closures) (cannot_change : list node) (b : bool) :
  schedule_solution is_local (traverse_unit flag u e) T ->
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
  FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
  FlambdaReaperRebuildSpec.exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_local_reads_used is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  FlambdaReaperCallingConventions.check_cc_closed (traverse_unit flag u e) T
    cannot_change
  = true ->
  FlambdaReaperCallingConventionsSpec.check_apply_widgets
    (traverse_unit flag u e) T
  = true ->
  FlambdaReaperRebuildSpec.program_refines_observably e
    (rebuild_unit_cc_with_types_from_tables is_local (traverse_unit flag u e)
       T sets cannot_change
       (FlambdaReaperCallingConventions.unit_code_deps flag u e) b e).
Proof.
  intros Hsched Hlocal Hfrag Hdc Hrk Hwf Hdist Hexits Hcheck Hlrs
    Hcheck_exact Hccc Hwid.
  pose proof (CCP.traverse_witness_code_ids flag u e) as Hcid.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  destruct (CCP.check_cc_closed_sound _ _ _ Hccc) as (ccw & Hcl).
  exact (proj1 (RP.exits_rel_flow false _ _
                  (RP.rebuild_cc_with_refines_checked_local false false flag
                     is_local u e T (fun n => mem_node n cannot_change) ccw b
                     _ Hlocal Hfrag
                     (proj1 (RP.any_kind_arguments_checked
                               (FlambdaReaperFlowSpec.unit_codes e)) e Hdc)
                     Hkinded Hwf Hexits Hcheck Hlrs Hcheck_exact
                     (subkinds_of_context_sound_all_closed is_local _ T sets _ _
                        (check_closed_sound is_local _ _ Hcheck) Hlocal
                        (check_field_used_exact_sound is_local _ _
                           Hcheck_exact))
                     (subkinds_of_context_deps _ _ _)
                     (subkinds_of_context_conts _ _ _ Hdist) Hrk Hcl
                     (CCP.check_apply_widgets_sound _ _ Hwid)
                     (CCP.check_witness_code_ids_sound _ Hcid)))).
Qed.

Theorem schedule_unbox_fixed_with_types_local_nr :
  schedule_unbox_fixed_with_types_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hcalls
    Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (schedule_cc_with_types_refines_observably_local flag is_local u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_unbox_fixed_with_types_refines_cc_nr flag
              is_local u e T cannot_change dominated to_unbox b nr Hslots
              Hfrag Hdist Hclosed Hcalls Hcheck)).
Qed.

Theorem schedule_unbox_fixed_with_types_observably_nr :
  schedule_unbox_fixed_with_types_observably_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hcalls Hcheck.
  exact (schedule_unbox_fixed_with_types_local_nr flag is_local u e
           T cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hcalls Hcheck).
Qed.

Theorem schedule_repr_fixed_with_types_local_nr :
  schedule_repr_fixed_with_types_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hrepr
    Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (schedule_cc_with_types_refines_observably_local flag is_local u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_fixed_with_types_refines_cc_nr flag is_local u e T
              cannot_change dominated to_unbox tcr b nr Hslots Hfrag Hclosed
              Hrepr Hcheck)).
Qed.

Theorem schedule_repr_fixed_with_types_observably_nr :
  schedule_repr_fixed_with_types_observably_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hrepr Hcheck.
  exact (schedule_repr_fixed_with_types_local_nr flag is_local u e T
           cannot_change dominated to_unbox tcr b nr Hsched Hslots Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hrepr Hcheck).
Qed.

Theorem schedule_unbox_nr_ind_with_types_local :
  schedule_unbox_nr_ind_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (schedule_cc_with_types_refines_observably_local flag is_local u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_unbox_nr_ind_with_types_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox b nr Hslots Hfrag Hdist Hclosed
              Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck)).
Qed.

Theorem schedule_unbox_nr_ind_with_types_observably :
  schedule_unbox_nr_ind_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (schedule_unbox_nr_ind_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_unit_never_with_types_local :
  schedule_unbox_unit_never_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (URUF.unit_never_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

Theorem schedule_unbox_unit_never_with_types_observably :
  schedule_unbox_unit_never_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind_with_types_observably flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hproj Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (URUF.unit_never_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.
