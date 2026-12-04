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

(* The proofs of FlambdaReaperRegionsScheduleSpec.v: those of
   FlambdaReaperRegionsProofs.v, FlambdaReaperRegionsCcProofs.v,
   FlambdaReaperRegionsUnboxProofs.v and FlambdaReaperRegionsFixedProofs.v,
   each in a module that imports its file, with the facts of the tables
   of the schedule in place of those of the least solution. Nothing here
   needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaPrimitiveModel
  FlambdaModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperCallingConventionsSpec
  FlambdaReaperUnboxing FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLeastSpec
  FlambdaReaperLocalFields FlambdaRegionsSpec FlambdaRegionsErasureSpec
  FlambdaRegionsCheckSpec FlambdaReaperRegionsSpec FlambdaReaperRegionsCcSpec
  FlambdaReaperRegionsUnboxSpec FlambdaReaperRegionsFixedSpec
  FlambdaReaperScheduleSpec FlambdaReaperRegionsScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperScheduleProofs.
From OxCamlFlambda2 Require FlambdaKindModel FlambdaMapProofs FlambdaMapSpec
  FlambdaModel FlambdaNameAbstractionProofs FlambdaNameAbstractionSpec
  FlambdaPrimitiveModel FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsProofs FlambdaReaperCallingConventionsSpec
  FlambdaReaperFlowProofs FlambdaReaperFlowSpec FlambdaReaperGraphSpec
  FlambdaReaperLeastProofs FlambdaReaperLeastSpec
  FlambdaReaperLocalFieldsProofs FlambdaReaperLocalFieldsSpec
  FlambdaReaperRebuild FlambdaReaperRebuildProofs FlambdaReaperRebuildSpec
  FlambdaReaperRegionsCcProofs FlambdaReaperRegionsCcRebuildProofs
  FlambdaReaperRegionsCcSpec FlambdaReaperRegionsFixedProofs
  FlambdaReaperRegionsFixedSpec FlambdaReaperRegionsKeepsProofs
  FlambdaReaperRegionsProofs FlambdaReaperRegionsRebuildProofs
  FlambdaReaperRegionsSpec FlambdaReaperRegionsTraverseProofs
  FlambdaReaperRegionsUnboxBaseProofs FlambdaReaperRegionsUnboxKeepsProofs
  FlambdaReaperRegionsUnboxProofs FlambdaReaperRegionsUnboxRebuildProofs
  FlambdaReaperRegionsUnboxSpec FlambdaReaperRegionsUnboxTraverseProofs
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperSolutionSpec
  FlambdaReaperTraversal FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsProofs FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesProofs FlambdaReaperUnboxingRefinesSpec
  FlambdaRegionsCallsProofs FlambdaRegionsCheckProofs
  FlambdaRegionsCheckSoundProofs FlambdaRegionsCheckSoundSpec
  FlambdaRegionsCheckSpec FlambdaRegionsErasureProofs FlambdaRegionsErasureSpec
  FlambdaRegionsSpec FlambdaRenameApartSpec FlambdaSemanticsProofs
  FlambdaSemanticsSpec FlambdaUnusedStaticsSpec FlambdaValueSpec
  FlambdaWellFormedSpec.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SCH.
  Import FlambdaReaperScheduleProofs.
  Abbreviation schedule_derivable := schedule_derivable (only parsing).
  Abbreviation schedule_field_used_exact := schedule_field_used_exact
    (only parsing).
  Abbreviation schedule_apply_widgets := schedule_apply_widgets
    (only parsing).
  Abbreviation schedule_unboxed_reads := schedule_unboxed_reads
    (only parsing).
End SCH.

(* ======================================================================== *)
(* Nothing from the constants                                               *)
(* ======================================================================== *)

(* The rules derive no alias from the node of all the constants, nor a
   local field read into it, whatever the guards; so no tuple of the
   schedule is one, and no usage of that node is that of another node
   (FlambdaReaperRegionsProofs.least_no_consts and
   FlambdaReaperRegionsCcProofs.least_usages_consts, of a least
   solution). *)
Module NC.
  Import FlambdaReaperRegionsProofs.

Lemma derivable_reading_no_consts (is_local : field -> bool) (G : graph)
    (S : solution) (r : field) :
  positions_ok G ->
  ~ derivable is_local G S (Atom_reading_field r Node_all_constants).
Proof.
  intros Hpos D. inversion D; subst.
  exact (po_accessor _ Hpos _ _ _ ltac:(eassumption) eq_refl).
Qed.

Lemma derivable_alias_no_consts (is_local : field -> bool) (G : graph)
    (S : solution) (n : node) :
  positions_ok G -> ~ derivable is_local G S (Atom_alias Node_all_constants n).
Proof.
  intros Hpos D. inversion D; subst;
    try (exact (po_alias _ Hpos _ _ ltac:(eassumption) eq_refl));
    try (exact (proj2 (po_propagate _ Hpos _ _ _ ltac:(eassumption))
                  eq_refl));
    try (exact (po_alias_if _ Hpos _ _ _ ltac:(eassumption) eq_refl));
    try (exact (po_accessor _ Hpos _ _ _ ltac:(eassumption) eq_refl));
    try (exact (proj2 (po_parameter _ Hpos _ _ _ ltac:(eassumption))
                  eq_refl)).
  match goal with
  | H : derivable _ _ _ (Atom_reading_field ?r Node_all_constants) |- _ =>
    exact (derivable_reading_no_consts is_local G S r Hpos H)
  end.
Qed.

Lemma sched_no_consts (is_local : field -> bool) (F : facts) (T : tables) :
  schedule_solution is_local F T -> positions_ok (graph_of_facts F) ->
  (∀ n, s_alias (solution_of_tables T) Node_all_constants n = false)
  ∧ (∀ r,
       s_reading_field (solution_of_tables T) r Node_all_constants = false).
Proof.
  intros [Hreach _] Hpos. split.
  - intros n.
    destruct (s_alias (solution_of_tables T) Node_all_constants n) eqn:E;
      [ exfalso | reflexivity ].
    exact (derivable_alias_no_consts is_local _ _ n Hpos
             (SCH.schedule_derivable is_local F T
                (Atom_alias Node_all_constants n) Hreach E)).
  - intros r.
    destruct (s_reading_field (solution_of_tables T) r Node_all_constants)
      eqn:E; [ exfalso | reflexivity ].
    exact (derivable_reading_no_consts is_local _ _ r Hpos
             (SCH.schedule_derivable is_local F T
                (Atom_reading_field r Node_all_constants) Hreach E)).
Qed.

Lemma sched_usages_consts (is_local : field -> bool) (F : facts)
    (T : tables) :
  schedule_solution is_local F T -> positions_ok (graph_of_facts F) ->
  ∀ a : node,
    s_usages (solution_of_tables T) a Node_all_constants = true ->
    a = Node_all_constants.
Proof.
  intros [Hreach _] Hpos a Ha.
  pose proof (SCH.schedule_derivable is_local F T
                (Atom_usages a Node_all_constants) Hreach Ha) as D.
  assert (Hgen : ∀ at0 : atom,
            derivable is_local (graph_of_facts F)
              (solution_of_tables FlambdaReaperLeast.empty_tables) at0 ->
            match at0 with
            | Atom_usages x usage =>
              usage = Node_all_constants -> x = Node_all_constants
            | _ => True
            end).
  { intros at0 Hd. induction Hd; try exact I;
      try (intros Hx; exact Hx).
    match goal with
    | IH : ?w = Node_all_constants -> ?t = Node_all_constants,
      Hal : derivable _ _ _ (Atom_alias ?t ?f)
      |- ?w = Node_all_constants -> ?f = Node_all_constants =>
      intros Hw; specialize (IH Hw); subst t; exfalso;
      exact (derivable_alias_no_consts is_local _ _ f Hpos Hal)
    end. }
  exact (Hgen _ D eq_refl).
Qed.

End NC.

(* ======================================================================== *)
(* The proofs of each file                                                  *)
(* ======================================================================== *)

Module RegionsS.
  Import FlambdaKindModel FlambdaPrimitiveModel FlambdaModel FlambdaMapSpec
    FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
    FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
    FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
    FlambdaReaperSolutionSpec FlambdaReaperFlowSpec FlambdaReaperRebuild
    FlambdaReaperRebuildSpec FlambdaReaperLeastSpec
    FlambdaReaperLocalFieldsSpec FlambdaRegionsSpec FlambdaRegionsErasureSpec
    FlambdaRegionsCheckSpec FlambdaRegionsCheckSoundSpec
    FlambdaReaperRegionsSpec FlambdaReaperRegionsRebuildProofs
    FlambdaReaperRegionsTraverseProofs FlambdaReaperRegionsProofs.

Theorem schedule_rebuild_regions_refines :
  schedule_rebuild_regions_refines_statement.
Proof.
  intros flag is_local u e T b cert base Hpl Hslots Hlocal Hfrag Hdc Hrk
    Hwf Hexits Hsched Hfe Hee Hfr Her Hcheck.
  apply (regions_refine_of_erased cert); try assumption.
  unfold erased_initial_state. rewrite erase_statics_empty.
  unfold rebuild_unit_from_tables, rebuild_unit.
  rewrite (rebuild_erase_commutes_with flag u e (solution_of_tables T)
             (consts_used (solution_of_tables T)) b Hpl
             (fun n Hn => proj2 (cu_usage (solution_of_tables T) n Hn))
             eq_refl eq_refl eq_refl eq_refl).
  remember (traverse_unit flag u e) as F eqn:HFdef.
  remember (traverse_unit flag u (erase [] e)) as F' eqn:HF'def.
  remember (solution_of_tables T) as sol eqn:Hsoldef.
  destruct (traverse_unit_rel flag u e Hpl) as (l & l' & HF & HF' & Hrel).
  destruct (traverse_unit_positions flag u e) as (l0 & HF0 & Hpos0).
  assert (Hpos : positions_ok (graph_of_facts F))
    by (rewrite HFdef, HF0; apply graph_positions, Hpos0).
  assert (Hgb : graph_below (graph_of_facts F) (graph_of_facts F'))
    by (rewrite HFdef, HF'def, HF, HF'; apply graph_below_of_rel, Hrel).
  assert (Hc : closed is_local (graph_of_facts F) sol)
    by (rewrite Hsoldef;
        exact (FlambdaReaperSolutionProofs.check_closed_sound is_local F T
                 (proj2 Hsched))).
  assert (Hexact : field_used_exact is_local (graph_of_facts F) sol)
    by (rewrite Hsoldef;
        exact (FlambdaReaperSolutionProofs.check_field_used_exact_sound
                 is_local F T
                 (SCH.schedule_field_used_exact is_local F T
                    Hsched))).
  destruct (NC.sched_no_consts is_local F T Hsched Hpos) as [Hna Hnr].
  rewrite <- Hsoldef in Hna, Hnr.
  assert (Hc' : closed is_local (graph_of_facts F') (consts_used sol))
    by exact (consts_used_closed is_local _ _ sol Hc Hna Hnr Hpos Hgb).
  assert (Hexact' : field_used_exact is_local (graph_of_facts F')
                      (consts_used sol))
    by exact (consts_used_exact is_local _ _ sol Hgb Hexact).
  assert (Hlrs' : local_reads_used is_local (graph_of_facts F')
                    (consts_used sol)).
  { intros base' rel to Has Hacc Hl. exfalso.
    destruct Hlocal as [Hno | Hpf]; [ rewrite Hno in Hl; discriminate Hl | ].
    rewrite HF'def in Hacc.
    destruct (FlambdaReaperFlowProofs.traverse_unit_reads_no_slot flag u
                (erase [] e) Hpf to rel base' Hacc) as [Hw Hfs].
    destruct (Hslots rel Hl) as [(w & ->) | (fs & ->)];
      [ exact (Hw w eq_refl) | exact (Hfs fs eq_refl) ]. }
  rewrite HF'def in Hc', Hlrs', Hexact'.
  pose proof (rebuild_refines_observably_gen flag is_local u (erase [] e)
                (consts_used sol) b (fresh_name (names_of e)) Hslots Hfrag
                Hdc Hrk Hwf Hexits Hc' Hlrs' Hexact' (fresh_name_erase e))
    as Hbase.
  rewrite <- HF'def in Hbase. exact Hbase.
Qed.

Theorem schedule_rebuild_regions_refines_checked :
  schedule_rebuild_regions_refines_checked_statement.
Proof.
  intros flag is_local u e T b cert base Hpl Hslots Hlocal Hfrag Hdc Hrk
    Hwf Hexits Hsched Hfe Hee Hcheck.
  apply (schedule_rebuild_regions_refines flag is_local u e T b cert base);
    try assumption.
  - exact (rebuild_keeps_fresh _ T b e base Hpl Hfe).
  - exact (rebuild_keeps_erasable _ T b e Hpl Hee).
Qed.

End RegionsS.

Module RegionsCcS.
  Import FlambdaKindModel FlambdaPrimitiveModel FlambdaModel FlambdaMapSpec
    FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
    FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
    FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
    FlambdaReaperSolutionSpec FlambdaReaperFlowSpec FlambdaReaperRebuild
    FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
    FlambdaReaperCallingConventionsSpec FlambdaReaperLeastSpec
    FlambdaReaperLocalFieldsSpec FlambdaRegionsSpec FlambdaRegionsErasureSpec
    FlambdaRegionsCheckSpec FlambdaReaperRegionsSpec FlambdaReaperRegionsCcSpec
    FlambdaReaperRegionsRebuildProofs FlambdaReaperRegionsTraverseProofs
    FlambdaReaperRegionsKeepsProofs FlambdaReaperRegionsCcRebuildProofs
    FlambdaReaperRegionsProofs FlambdaReaperRegionsCcProofs.

Theorem schedule_rebuild_cc_regions_refines :
  schedule_rebuild_cc_regions_refines_statement.
Proof.
  intros flag is_local u e T b cert base Hpl0 Hslots Hlocal Hfrag Hdc Hrk
    Hwf Hexits Hsched Hwidgets Hfe Hee Hcheck.
  pose proof Hpl0 as Hpl1. unfold regions_cc_plain in Hpl1.
  apply andb_true_iff in Hpl1 as [Hpl Hrp].
  apply (regions_refine_of_erased cert); try assumption;
    [ apply rebuild_cc_keeps_fresh | apply rebuild_cc_keeps_erasable | ];
    try assumption.
  unfold erased_initial_state. rewrite erase_statics_empty.
  unfold rebuild_unit_cc_from_tables, rebuild_unit_cc.
  rewrite (rebuild_cc_erase_commutes_with flag u e (solution_of_tables T)
             (consts_used (solution_of_tables T)) b
             (fun n => mem_node n
                         (derive_cannot_change (traverse_unit flag u e) T))
             Hpl Hrp (fun n Hn => proj2 (cu_usage (solution_of_tables T) n Hn))
             eq_refl eq_refl eq_refl eq_refl).
  destruct (FlambdaReaperCallingConventionsProofs.check_cc_closed_sound
              (traverse_unit flag u e) T
              (derive_cannot_change (traverse_unit flag u e) T)
              (proj1 (FlambdaReaperCallingConventionsProofs
                      .derive_cannot_change_least _ _)))
    as (w & Hccl).
  pose proof (FlambdaReaperCallingConventionsProofs.check_apply_widgets_sound
                _ _ (SCH.schedule_apply_widgets is_local
                       (traverse_unit flag u e) T Hslots Hsched Hwidgets))
    as Hwid.
  pose proof (FlambdaReaperCallingConventionsProofs
              .check_witness_code_ids_sound _
                (FlambdaReaperCallingConventionsProofs.traverse_witness_code_ids
                   flag u (erase [] e)))
    as Hcid.
  remember (traverse_unit flag u e) as F eqn:HFdef.
  remember (traverse_unit flag u (erase [] e)) as F' eqn:HF'def.
  remember (solution_of_tables T) as sol eqn:Hsoldef.
  destruct (traverse_unit_rel flag u e Hpl) as (l & l' & HF & HF' & Hrel).
  destruct (traverse_unit_positions flag u e) as (l0 & HF0 & Hpos0).
  assert (Hpos : positions_ok (graph_of_facts F))
    by (rewrite HFdef, HF0; apply graph_positions, Hpos0).
  assert (Hgb : graph_below (graph_of_facts F) (graph_of_facts F'))
    by (rewrite HFdef, HF'def, HF, HF'; apply graph_below_of_rel, Hrel).
  assert (Hc : closed is_local (graph_of_facts F) sol)
    by (rewrite Hsoldef;
        exact (FlambdaReaperSolutionProofs.check_closed_sound is_local F T
                 (proj2 Hsched))).
  assert (Hexact : field_used_exact is_local (graph_of_facts F) sol)
    by (rewrite Hsoldef;
        exact (FlambdaReaperSolutionProofs.check_field_used_exact_sound
                 is_local F T
                 (SCH.schedule_field_used_exact is_local F T
                    Hsched))).
  destruct (NC.sched_no_consts is_local F T Hsched Hpos) as [Hna Hnr].
  pose proof (NC.sched_usages_consts is_local F T Hsched Hpos) as Hus.
  try rewrite <- Hsoldef in Hna; try rewrite <- Hsoldef in Hnr;
    try rewrite <- Hsoldef in Hus; try rewrite <- Hsoldef in Hccl;
    try rewrite <- Hsoldef in Hwid.
  assert (Hc' : closed is_local (graph_of_facts F') (consts_used sol))
    by exact (consts_used_closed is_local _ _ sol Hc Hna Hnr Hpos Hgb).
  assert (Hexact' : field_used_exact is_local (graph_of_facts F')
                      (consts_used sol))
    by exact (consts_used_exact is_local _ _ sol Hgb Hexact).
  assert (Hlrs' : local_reads_used is_local (graph_of_facts F')
                    (consts_used sol)).
  { intros base' rel to Has Hacc Hl. exfalso.
    destruct Hlocal as [Hno | Hpf]; [ rewrite Hno in Hl; discriminate Hl | ].
    rewrite HF'def in Hacc.
    destruct (FlambdaReaperFlowProofs.traverse_unit_reads_no_slot flag u
                (erase [] e) Hpf to rel base' Hacc) as [Hw Hfs].
    destruct (Hslots rel Hl) as [(w' & ->) | (fs & ->)];
      [ exact (Hw w' eq_refl) | exact (Hfs fs eq_refl) ]. }
  pose proof (cc_closed_consts _ _ sol _ _ Hpos Hgb Hus Hccl) as Hccl'.
  pose proof (widgets_consts _ _ sol Hgb Hwid) as Hwid'.
  rewrite HF'def in Hc', Hlrs', Hexact', Hccl', Hwid', Hcid.
  pose proof (rebuild_cc_refines_observably_gen flag is_local u (erase [] e)
                (consts_used sol)
                (fun n => mem_node n (derive_cannot_change F T))
                (fun n => w n || node_eqb n Node_all_constants) b
                (fresh_name (names_of e)) Hslots Hfrag Hdc Hrk Hwf Hexits Hc'
                Hlrs' Hexact' (fresh_name_erase e) Hccl' Hwid' Hcid)
    as Hbase.
  rewrite <- HF'def in Hbase. exact Hbase.
Qed.

Theorem schedule_rebuild_cc_auto_regions_refines :
  schedule_rebuild_cc_auto_regions_refines_statement.
Proof.
  intros is_local u e T b cert base Hpl Hslots Hlocal Hfrag Hdc Hrk Hwf
    Hexits Hsched Hfe Hee Hcheck.
  exact (schedule_rebuild_cc_regions_refines Auto is_local u e T b cert base Hpl
           Hslots Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched
           (FlambdaReaperLeastProofs.traverse_widgets_read_only u e) Hfe Hee
           Hcheck).
Qed.

End RegionsCcS.

Module RegionsUnboxS.
  Import FlambdaKindModel FlambdaPrimitiveModel FlambdaModel FlambdaMapSpec
    FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
    FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
    FlambdaUnusedStaticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
    FlambdaReaperSolution FlambdaReaperSolutionSpec FlambdaReaperFlowSpec
    FlambdaReaperRebuild FlambdaReaperRebuildSpec
    FlambdaReaperCallingConventions FlambdaReaperUnboxing
    FlambdaReaperUnboxingRefinesSpec FlambdaReaperLeastSpec
    FlambdaReaperLocalFieldsSpec FlambdaRegionsSpec FlambdaRegionsErasureSpec
    FlambdaRegionsCheckSpec FlambdaReaperRegionsSpec
    FlambdaReaperRegionsUnboxSpec FlambdaReaperRegionsRebuildProofs
    FlambdaReaperRegionsTraverseProofs FlambdaReaperRegionsUnboxBaseProofs
    FlambdaReaperRegionsUnboxRebuildProofs
    FlambdaReaperRegionsUnboxTraverseProofs FlambdaReaperRegionsUnboxProofs.

Theorem schedule_rebuild_unbox_regions_refines :
  schedule_rebuild_unbox_regions_refines_statement.
Proof.
  intros flag is_local u e T max_unbox_size lambda_lifting b cert base Hpl
    Hslots Hfrag Hstatic Hrk Hwf Hexits Hsched Hlocal Hreads Hfe Hee Hcheck.
  set (D := derive_dominated T) in *.
  set (U := least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
              lambda_lifting) in *.
  set (sol := solution_of_tables T).
  set (sol' := FlambdaReaperRegionsProofs.consts_used sol).
  assert (Hcf' : closure_free (erase [] e) = true)
    by exact (proj1 (URP.local_closure_free _ _) _ _ _ Hlocal).
  assert (Hcf : closure_free e = true)
    by exact (proj1 closure_free_of_erase e [] Hcf').
  assert (Hloc : regions_local e = true)
    by (unfold regions_local; rewrite Hpl, Hcf; reflexivity).
  assert (Hc : closed is_local (graph_of_facts (traverse_unit flag u e)) sol)
    by exact (FlambdaReaperSolutionProofs.check_closed_sound is_local _ T
                (proj2 Hsched)).
  assert (Hnu : regions_not_unboxed D U e = true)
    by (apply regions_not_unboxed_any_source;
        exact (closed_regions_any_source flag is_local u e T Hloc Hfrag Hc)).
  apply (FlambdaReaperRegionsProofs.regions_refine_of_erased cert base e);
    try assumption.
  - apply rebuild_unbox_keeps_fresh; assumption.
  - apply rebuild_unbox_keeps_erasable; assumption.
  - unfold erased_initial_state.
    rewrite FlambdaReaperRegionsProofs.erase_statics_empty.
    destruct (unboxed_fields_of_names (traverse_unit flag u e) T
                (bound_code_my_closures e) D U (fresh_name (names_of e)))
      as [ub next] eqn:Hub.
    rewrite (rebuild_unbox_erase_commutes_with flag u e T sol'
               (derive_cannot_change (traverse_unit flag u e) T)
               (unit_code_deps flag u e) D U b ub next Hloc Hnu
               (fun n Hn => proj2 (FlambdaReaperRegionsProofs.cu_usage sol n
                                     Hn))
               eq_refl eq_refl Hub).
    (* The solution of the erased unit. *)
    destruct (traverse_unit_rel flag u e Hpl) as (l & l' & HF & HF' & Hrel).
    destruct (traverse_unit_positions flag u e) as (l0 & HF0 & Hpos0).
    assert (Hpos : FlambdaReaperRegionsProofs.positions_ok
                     (graph_of_facts (traverse_unit flag u e)))
      by (rewrite HF0;
          apply FlambdaReaperRegionsProofs.graph_positions, Hpos0).
    assert (Hgb : FlambdaReaperRegionsProofs.graph_below
                    (graph_of_facts (traverse_unit flag u e))
                    (graph_of_facts (traverse_unit flag u (erase [] e))))
      by (rewrite HF, HF';
          apply FlambdaReaperRegionsProofs.graph_below_of_rel, Hrel).
    assert (Hexact : field_used_exact is_local
                       (graph_of_facts (traverse_unit flag u e)) sol)
      by exact (FlambdaReaperSolutionProofs.check_field_used_exact_sound
                  is_local _ T
                  (SCH.schedule_field_used_exact is_local _
                     T Hsched)).
    destruct (NC.sched_no_consts is_local _ T Hsched
                Hpos) as [Hna Hnr].
    assert (Hc' : closed is_local
                    (graph_of_facts (traverse_unit flag u (erase [] e))) sol')
      by exact (FlambdaReaperRegionsProofs.consts_used_closed is_local _ _ sol
                  Hc Hna Hnr Hpos Hgb).
    assert (Hexact' : field_used_exact is_local
                        (graph_of_facts (traverse_unit flag u (erase [] e)))
                        sol')
      by exact (FlambdaReaperRegionsProofs.consts_used_exact is_local _ _ sol
                  Hgb Hexact).
    assert (Hlrs' : local_reads_used is_local
                      (graph_of_facts (traverse_unit flag u (erase [] e)))
                      sol').
    { intros base' rel to Has Hacc Hl. exfalso.
      destruct (FlambdaReaperFlowProofs.traverse_unit_reads_no_slot flag u
                  (erase [] e) (proj1 closure_free_projection_free _ Hcf') to
                  rel base' Hacc) as [Hw Hfs].
      destruct (Hslots rel Hl) as [(w & ->) | (fs & ->)];
        [ exact (Hw w eq_refl) | exact (Hfs fs eq_refl) ]. }
    (* The unboxed fields of the erased unit. *)
    assert (Hub' : unboxed_fields_of_names (traverse_unit flag u (erase [] e))
                     T (bound_code_my_closures (erase [] e)) D U
                     (fresh_name (names_of e))
                   = (ub, next))
      by (rewrite unboxed_fields_erase; [ exact Hub | exact Hpl ]).
    assert (Hloc' : local_expr ub sol' [] [] (erase [] e) = true).
    { rewrite (proj1 (local_expr_ext ub sol sol' (fun _ => eq_refl))).
      rewrite (local_unboxing_names (traverse_unit flag u (erase [] e)) T D U
                 (erase [] e) (fresh_name (names_of e))) in Hlocal.
      rewrite Hub' in Hlocal. exact Hlocal. }
    assert (Hcheck' : check_unboxed_reads (traverse_unit flag u (erase [] e))
                        T D U = true).
    { rewrite check_unboxed_reads_reads, HF'.
      destruct Hrel as [(HC & HA & _ & _) _].
      unfold reads_of. rewrite HC, HA.
      change (check_unboxed_reads (reads_of (facts_of_list l)) T D U = true).
      rewrite <- HF, <- check_unboxed_reads_reads.
      exact (SCH.schedule_unboxed_reads is_local _ T
               (derive_cannot_change (traverse_unit flag u e) T)
               max_unbox_size lambda_lifting Hsched Hreads). }
    apply (URP.refines_observably_refines _
             (State (rebuild_expr (traverse_unit flag u (erase [] e)) sol' b
                       (static_names code_ids_bound (erase [] e))
                       (fresh_name (names_of e)) None
                       FlambdaReaperRebuild.empty_env (erase [] e))
                [] [] empty_static_env empty_heap no_reads)).
    + exact (FlambdaReaperRegionsProofs.rebuild_refines_observably_gen
               flag is_local u (erase [] e) sol' b (fresh_name (names_of e))
               Hslots Hfrag
               (FlambdaReaperRebuildProofs.static_constants_any_kind_arguments
                  _ _ Hstatic)
               Hrk Hwf Hexits Hc' Hlrs' Hexact'
               (FlambdaReaperRegionsProofs.fresh_name_erase e)).
    + exact (URP.rebuild_unbox_refines_rebuild_sol None flag is_local u
               (erase [] e) T sol'
               (fun n => mem_node n
                           (derive_cannot_change (traverse_unit flag u e) T))
               (unit_code_deps flag u e) D U b (fresh_name (names_of e))
               (fresh_name (names_of e)) next ub Hslots Hfrag Hc'
               (coherent_consts_used T) (fresh_name_erase_le e) Hub' Hloc'
               Hcheck').
Qed.

End RegionsUnboxS.

Module RegionsFixedS.
  Import FlambdaKindModel FlambdaPrimitiveModel FlambdaModel FlambdaMapSpec
    FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
    FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
    FlambdaUnusedStaticsSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
    FlambdaReaperSolution FlambdaReaperSolutionSpec FlambdaReaperFlowSpec
    FlambdaReaperRebuild FlambdaReaperRebuildSpec
    FlambdaReaperCallingConventions FlambdaReaperUnboxing
    FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
    FlambdaReaperLeastSpec FlambdaReaperLocalFieldsSpec FlambdaRegionsSpec
    FlambdaRegionsErasureSpec FlambdaRegionsCheckSpec FlambdaReaperRegionsSpec
    FlambdaReaperRegionsUnboxSpec FlambdaReaperRegionsFixedSpec
    FlambdaReaperRegionsFixedProofs.

Theorem schedule_rebuild_unbox_fixed_regions_refines :
  schedule_rebuild_unbox_fixed_regions_refines_statement.
Proof.
  intros flag is_local u e T max_unbox_size lambda_lifting b cert base Hloc
    Hnames Hslots Hfrag Hdc Hrk Hwf Hexits Hsched Hcl Hlrs Hexact Hcc Hwid
    Hcalls Hreads Hfe Hee Hcheck.
  apply (rebuild_unbox_fixed_regions_refines flag is_local u e T _ _ _ b cert
           base); try assumption.
  apply RUP.regions_not_unboxed_any_source.
  apply (RUP.closed_regions_any_source flag is_local u e T Hloc Hfrag).
  exact (FlambdaReaperSolutionProofs.check_closed_sound is_local _ T
           (proj2 Hsched)).
Qed.

End RegionsFixedS.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_rebuild_regions_refines :
  schedule_rebuild_regions_refines_statement.
Proof. exact RegionsS.schedule_rebuild_regions_refines. Qed.

Theorem schedule_rebuild_regions_refines_checked :
  schedule_rebuild_regions_refines_checked_statement.
Proof. exact RegionsS.schedule_rebuild_regions_refines_checked. Qed.

Theorem schedule_rebuild_cc_regions_refines :
  schedule_rebuild_cc_regions_refines_statement.
Proof. exact RegionsCcS.schedule_rebuild_cc_regions_refines. Qed.

Theorem schedule_rebuild_cc_auto_regions_refines :
  schedule_rebuild_cc_auto_regions_refines_statement.
Proof. exact RegionsCcS.schedule_rebuild_cc_auto_regions_refines. Qed.

Theorem schedule_rebuild_unbox_regions_refines :
  schedule_rebuild_unbox_regions_refines_statement.
Proof. exact RegionsUnboxS.schedule_rebuild_unbox_regions_refines. Qed.

Theorem schedule_rebuild_unbox_fixed_regions_refines :
  schedule_rebuild_unbox_fixed_regions_refines_statement.
Proof. exact RegionsFixedS.schedule_rebuild_unbox_fixed_regions_refines. Qed.
