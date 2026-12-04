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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresResolvedSpec.v.
   Nothing here needs review.

   A closure of code with no code dep gives its witness any source and
   holds it at the field of known arity (as in
   FlambdaReaperUnboxingRefinesClosuresPairedProofs
   .witnesses_unpaired_unresolved, [unresolved_witness]). The facts of the
   first rebuilt unit, renamed, are within those of the unit at the
   constructors of the fields that are not real (the call witnesses) and
   at the inputs any source ([within_constructor], [within_any_source]),
   so the unit has a witness of known arity with any source, which the
   paired witnesses of a unit with its closures resolved exclude. The
   statements apply those of
   FlambdaReaperUnboxingRefinesClosuresUsageTablesProofs.v and
   FlambdaReaperUnboxingRefinesClosuresScheduleTypesProofs.v with the
   check derived ([resolved_of_unit]), or compose the statements of
   FlambdaReaperUnboxingRefinesClosuresUsageUpProofs.v with the link for
   the least tables of the first rebuilt unit. The example is computed on
   goals. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec
  FlambdaReaperUnboxingRefinesClosuresUsageSpec
  FlambdaReaperUnboxingRefinesClosuresUsageRunSpec
  FlambdaReaperUnboxingRefinesClosuresUsageUpSpec
  FlambdaReaperUnboxingRefinesClosuresUsageTablesSpec
  FlambdaReaperUnboxingRefinesClosuresResolvedSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperScheduleSpec
  FlambdaReaperSolutionProofs FlambdaReaperFlowProofs
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperTypesScheduleRebuildProofs
  FlambdaReaperUnboxingRefinesClosuresPairedProofs
  FlambdaReaperUnboxingRefinesClosuresUsageUpProofs
  FlambdaReaperUnboxingRefinesClosuresUsageTablesProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleTypesProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module PP.
  Import FlambdaReaperUnboxingRefinesClosuresPairedProofs.
  Abbreviation before_resolve := before_resolve (only parsing).
  Abbreviation resolve_deps := resolve_deps (only parsing).
  Abbreviation closure_fold_none := closure_fold_none (only parsing).
  Abbreviation constructor_in_facts := constructor_in_facts (only parsing).
  Abbreviation any_source_in_facts := any_source_in_facts (only parsing).
  Abbreviation traverse_unit_acc_eq := traverse_unit_acc_eq (only parsing).
  Abbreviation forallb_false_ex := forallb_false_ex (only parsing).
  Abbreviation witnesses_paired_resolved :=
    witnesses_paired_resolved (only parsing).
  Abbreviation live_calls_used := live_calls_used (only parsing).
End PP.
Module CSP.
  Import FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
  Abbreviation schedule_live_calls_used :=
    schedule_live_calls_used (only parsing).
End CSP.
Module SL.
  Import FlambdaReaperSolutionProofs.
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
End SL.
Module UT.
  Import FlambdaReaperUnboxingRefinesClosuresUsageTablesProofs.
  Abbreviation traverse_known_witnesses_quiet :=
    traverse_known_witnesses_quiet (only parsing).
  Abbreviation usage_run_link_of_tables :=
    usage_run_link_of_tables (only parsing).
  Abbreviation usage_run_link_of_least_tables :=
    usage_run_link_of_least_tables (only parsing).
  Abbreviation rebuild_repr_usage_tables_refines_cc :=
    rebuild_repr_usage_tables_refines_cc (only parsing).
  Abbreviation rebuild_repr_usage_tables_observably :=
    rebuild_repr_usage_tables_observably (only parsing).
  Abbreviation rebuild_repr_usage_tables_local :=
    rebuild_repr_usage_tables_local (only parsing).
  Abbreviation rebuild_repr_usage_tables_with_types_refines_cc :=
    rebuild_repr_usage_tables_with_types_refines_cc (only parsing).
  Abbreviation rebuild_repr_usage_tables_with_types_local :=
    rebuild_repr_usage_tables_with_types_local (only parsing).
  Abbreviation rebuild_repr_usage_tables_with_types_observably :=
    rebuild_repr_usage_tables_with_types_observably (only parsing).
End UT.
Module UU.
  Import FlambdaReaperUnboxingRefinesClosuresUsageUpProofs.
  Abbreviation rebuild_repr_usage_link_refines_cc :=
    rebuild_repr_usage_link_refines_cc (only parsing).
  Abbreviation rebuild_repr_usage_link_observably :=
    rebuild_repr_usage_link_observably (only parsing).
  Abbreviation rebuild_repr_usage_link_local :=
    rebuild_repr_usage_link_local (only parsing).
  Abbreviation rebuild_repr_usage_link_with_types_refines_cc :=
    rebuild_repr_usage_link_with_types_refines_cc (only parsing).
  Abbreviation rebuild_repr_usage_link_with_types_local :=
    rebuild_repr_usage_link_with_types_local (only parsing).
  Abbreviation rebuild_repr_usage_link_with_types_observably :=
    rebuild_repr_usage_link_with_types_observably (only parsing).
End UU.
Module STP.
  Import FlambdaReaperUnboxingRefinesClosuresScheduleTypesProofs.
  Abbreviation schedule_repr_usage_tables_with_types_local :=
    schedule_repr_usage_tables_with_types_local (only parsing).
  Abbreviation schedule_repr_usage_tables_with_types_observably :=
    schedule_repr_usage_tables_with_types_observably (only parsing).
End STP.
Module URP.
  Import FlambdaReaperUnboxingRefinesProofs.
  Abbreviation refines_observably_refines := refines_observably_refines
    (only parsing).
End URP.
Module TSR.
  Import FlambdaReaperTypesScheduleRebuildProofs.
  Abbreviation schedule_cc_with_types_refines_observably_local :=
    schedule_cc_with_types_refines_observably_local (only parsing).
End TSR.
Module FP.
  Import FlambdaReaperFlowProofs.
  Abbreviation old_premise_local_reads_used := old_premise_local_reads_used
    (only parsing).
End FP.

Abbreviation known := (Field_call_witness Known_arity_code_pointer).

Ltac acc_cbn :=
  cbn [fresh fst snd acc_next acc_facts acc_code_deps acc_apply_deps
       acc_closure_deps acc_symbols add_facts add_fact].

(* ======================================================================== *)
(* The derivation                                                           *)
(* ======================================================================== *)

(* A closure of code with no code dep: its witness of known arity has any
   source. *)
Lemma unresolved_witness (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  closures_resolved flag u e = false ->
  ∃ b w,
    (b, known, w) ∈ f_constructor (traverse_unit flag u e)
    ∧ mem_node w (f_any_source (traverse_unit flag u e)) = true.
Proof.
  intros Hres.
  unfold closures_resolved, unit_code_deps in Hres.
  rewrite PP.traverse_unit_acc_eq in Hres.
  set (A := PP.before_resolve flag u e) in *.
  set (syms := static_names symbols_of_binding e) in *.
  destruct (PP.resolve_deps syms A) as (Ecd & Ecl & _).
  rewrite Ecd, Ecl in Hres.
  apply PP.forallb_false_ex in Hres as (d & Hd & Hn).
  destruct (lookup (cld_closure_code_id d) (acc_code_deps A)) eqn:Hnone;
    [ discriminate Hn | ].
  assert (Hw : ∃ w,
            Fact_any_source w ∈ acc_facts (resolve_delayed_deps syms A)
            ∧ Fact_constructor (cld_let_bound_name_of_the_closure d)
                known w
              ∈ acc_facts (resolve_delayed_deps syms A)).
  { unfold resolve_delayed_deps. cbv zeta.
    match goal with
    | |- context [List.fold_left ?f (acc_closure_deps ?b) ?b] =>
      destruct (PP.closure_fold_none (acc_code_deps A) (acc_closure_deps b)
                  b d Hd Hnone) as (w & H1 & H2)
    end.
    exists w. acc_cbn. split; apply in_or_app; right; assumption. }
  destruct Hw as (w & H1 & H2).
  assert (Hunit : traverse_unit flag u e
                  = facts_of_list (acc_facts (resolve_delayed_deps syms A)))
    by reflexivity.
  rewrite Hunit.
  exists (cld_let_bound_name_of_the_closure d), w. split;
    [ exact (PP.constructor_in_facts _ _ _ _ H2)
    | exact (PP.any_source_in_facts _ _ H1) ].
Qed.

Lemma inb_In {A : Type} (eq_dec : ∀ a b : A, {a = b} + {a <> b}) (a : A)
    (l : list A) :
  inb eq_dec a l = true -> a ∈ l.
Proof.
  unfold inb. destruct (in_dec eq_dec a l); [ auto | discriminate ].
Qed.

Lemma list_within_In {A : Type} (eq_dec : ∀ a b : A, {a = b} + {a <> b})
    (l l' : list A) (a : A) :
  list_within eq_dec l l' = true -> a ∈ l -> a ∈ l'.
Proof.
  unfold list_within. rewrite forallb_forall. intros H Ha.
  specialize (H a Ha). destruct (in_dec eq_dec a l'); [ auto | discriminate ].
Qed.

(* The field of known arity is not real: poison never replaces it. *)
Lemma poison_known_false (is_local : field -> bool) (F : facts) (T : tables)
    (b w : node) :
  poison_constructor_ok is_local F T b known w = false.
Proof.
  unfold poison_constructor_ok. cbn [is_real_field].
  rewrite andb_false_r. reflexivity.
Qed.

Section Within.

Variable is_local : field -> bool.
Variable r : list (node * node).
Variables F1 F : facts.
Variable T : tables.
Hypothesis Hw : analysis_within_read is_local r F1 F T = true.

Lemma within_facts : facts_poison_ok is_local F T (rename_facts r F1) = true.
Proof.
  unfold analysis_within_read in Hw. apply andb_true_iff in Hw as [_ H].
  exact H.
Qed.

Lemma within_constructor (b w : node) :
  (b, known, w) ∈ f_constructor F1 ->
  (renamed r b, known, renamed r w) ∈ f_constructor F.
Proof.
  intros Hb. pose proof within_facts as H. unfold facts_poison_ok in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[[[[[[[[_ _] _] Hcons] _] _] _] _] _] _] _] _].
  rewrite forallb_forall in Hcons.
  assert (Hin : (renamed r b, known, renamed r w)
                ∈ f_constructor (rename_facts r F1)).
  { cbn [rename_facts f_constructor]. apply in_map_iff.
    exists (b, known, w). split; [ reflexivity | exact Hb ]. }
  specialize (Hcons _ Hin). cbv beta iota in Hcons.
  rewrite poison_known_false, orb_false_r in Hcons.
  exact (inb_In _ _ _ Hcons).
Qed.

Lemma within_any_source (w : node) :
  mem_node w (f_any_source F1) = true ->
  mem_node (renamed r w) (f_any_source F) = true.
Proof.
  intros Hw1. pose proof within_facts as H. unfold facts_poison_ok in H.
  repeat rewrite andb_true_iff in H.
  destruct H as [[[[[[[[[[[_ _] _] _] _] _] _] _] _] Hany] _] _].
  apply SL.mem_node_In. apply (list_within_In _ _ _ _ Hany).
  cbn [rename_facts f_any_source]. apply in_map.
  apply SL.mem_node_In. exact Hw1.
Qed.

End Within.

Theorem rebuilt_closures_resolved : rebuilt_closures_resolved_statement.
Proof.
  intros flag is_local u e e1 T r Hres Hw.
  destruct (closures_resolved flag u e1) eqn:E; [ reflexivity | exfalso ].
  destruct (unresolved_witness flag u e1 E) as (b & w & Hb & Hany).
  pose proof (within_constructor is_local r _ _ T Hw b w Hb) as Hc.
  pose proof (within_any_source is_local r _ _ T Hw w Hany) as Ha.
  pose proof (PP.witnesses_paired_resolved flag u e Hres) as Hp.
  unfold witnesses_paired in Hp. rewrite forallb_forall in Hp.
  specialize (Hp _ Hc). cbv beta iota in Hp.
  rewrite SL.field_eqb_refl, Ha in Hp. discriminate Hp.
Qed.

Theorem rebuilt_known_witnesses_quiet :
  rebuilt_known_witnesses_quiet_statement.
Proof.
  intros flag is_local u e e1 T r Hres Hw.
  exact (UT.traverse_known_witnesses_quiet flag u e1
           (rebuilt_closures_resolved flag is_local u e e1 T r Hres Hw)).
Qed.

Theorem resolved_run_link_of_tables :
  resolved_run_link_of_tables_statement.
Proof.
  intros flag is_local u e e1 T T1 cc up r Hslots Hfrag Hc Hlr Hcc Hres Hs
    Hok Hw Hlive.
  exact (UT.usage_run_link_of_tables flag is_local u e T T1 cc up r _
           Hslots Hfrag Hc Hlr Hcc Hres Hs
           (rebuilt_known_witnesses_quiet flag is_local u e e1 T r Hres Hw)
           Hok Hw Hlive).
Qed.

Theorem resolved_run_link_of_least_tables :
  resolved_run_link_of_least_tables_statement.
Proof.
  intros flag is_local u e e1 T T1 cc up r Hslots Hfrag Hc Hlr Hcc Hres Hl
    Hok Hw Hlive.
  exact (UT.usage_run_link_of_least_tables flag is_local u e T T1 cc up r _
           Hslots Hfrag Hc Hlr Hcc Hres Hl
           (rebuilt_known_witnesses_quiet flag is_local u e e1 T r Hres Hw)
           Hok Hw Hlive).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Section Example.

Local Abbreviation e := KeptClosureExample.unit_expr.
Local Abbreviation T := KeptClosureExample.tables.
Local Abbreviation cc := KeptClosureExample.cannot_change.
Local Abbreviation u := FlambdaReaperUnboxing.Examples.interface.

Lemma example_resolved : closures_resolved Auto u e = true.
Proof. vm_compute. reflexivity. Qed.

Lemma example_rebuilt_unresolved :
  closures_resolved Auto u (first_rebuild Auto u e T cc true) = false.
Proof. vm_compute. reflexivity. Qed.

End Example.

Theorem kept_closure_example : kept_closure_example_statement.
Proof.
  unfold kept_closure_example_statement. cbv zeta.
  split;
    [ apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40);
      vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact example_resolved | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact example_rebuilt_unresolved | ].
  intros r.
  match goal with
  | |- analysis_within_read ?il r ?F1 ?F ?T0 = false =>
    destruct (analysis_within_read il r F1 F T0) eqn:Ew;
      [ exfalso | reflexivity ];
    pose proof (rebuilt_closures_resolved Auto il _ _ _ T0 r example_resolved
                  Ew) as Hr
  end.
  rewrite example_rebuilt_unresolved in Hr. discriminate Hr.
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The check of the first rebuilt unit, from the hypotheses. *)
Ltac resolved_of_unit :=
  match goal with
  | Hres : closures_resolved ?flag ?u ?e = true,
    Hw : analysis_within_read ?il ?r (traverse_unit ?flag ?u ?e1)
           (traverse_unit ?flag ?u ?e) ?T = true
    |- closures_resolved ?flag ?u ?e1 = true =>
    exact (rebuilt_closures_resolved flag il u e e1 T r Hres Hw)
  end.

(* The statement [thm] at the same arguments, each premise a hypothesis,
   the check of the first rebuilt unit derived. *)
Ltac resolved_from thm :=
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r;
  intros;
  apply (thm flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r);
  first [ match goal with H : ?P |- ?P => exact H end | resolved_of_unit ].

(* The statement [thm] of the usage link at the same arguments, the link
   by [usage_run_link_of_least_tables]. *)
Ltac resolved_least thm :=
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r;
  intros;
  apply (thm flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
  first
    [ match goal with H : ?P |- ?P => exact H end
    | apply (UT.usage_run_link_of_least_tables flag is_local u e T T1 cc up
               r);
      first
        [ match goal with H : ?P |- ?P => exact H end
        | apply UT.traverse_known_witnesses_quiet; resolved_of_unit ] ].

Theorem rebuild_repr_resolved_refines_cc :
  rebuild_repr_resolved_refines_cc_statement.
Proof. resolved_from UT.rebuild_repr_usage_tables_refines_cc. Qed.

Theorem rebuild_repr_resolved_observably :
  rebuild_repr_resolved_observably_statement.
Proof. resolved_from UT.rebuild_repr_usage_tables_observably. Qed.

Theorem rebuild_repr_resolved_local :
  rebuild_repr_resolved_local_statement.
Proof. resolved_from UT.rebuild_repr_usage_tables_local. Qed.

Theorem rebuild_repr_resolved_with_types_refines_cc :
  rebuild_repr_resolved_with_types_refines_cc_statement.
Proof. resolved_from UT.rebuild_repr_usage_tables_with_types_refines_cc. Qed.

Theorem rebuild_repr_resolved_with_types_local :
  rebuild_repr_resolved_with_types_local_statement.
Proof. resolved_from UT.rebuild_repr_usage_tables_with_types_local. Qed.

Theorem rebuild_repr_resolved_with_types_observably :
  rebuild_repr_resolved_with_types_observably_statement.
Proof.
  resolved_from UT.rebuild_repr_usage_tables_with_types_observably.
Qed.

Theorem rebuild_repr_resolved_least_refines_cc :
  rebuild_repr_resolved_least_refines_cc_statement.
Proof. resolved_least UU.rebuild_repr_usage_link_refines_cc. Qed.

Theorem rebuild_repr_resolved_least_observably :
  rebuild_repr_resolved_least_observably_statement.
Proof. resolved_least UU.rebuild_repr_usage_link_observably. Qed.

Theorem rebuild_repr_resolved_least_local :
  rebuild_repr_resolved_least_local_statement.
Proof. resolved_least UU.rebuild_repr_usage_link_local. Qed.

Theorem rebuild_repr_resolved_least_with_types_refines_cc :
  rebuild_repr_resolved_least_with_types_refines_cc_statement.
Proof. resolved_least UU.rebuild_repr_usage_link_with_types_refines_cc. Qed.

Theorem rebuild_repr_resolved_least_with_types_local :
  rebuild_repr_resolved_least_with_types_local_statement.
Proof. resolved_least UU.rebuild_repr_usage_link_with_types_local. Qed.

Theorem rebuild_repr_resolved_least_with_types_observably :
  rebuild_repr_resolved_least_with_types_observably_statement.
Proof.
  resolved_least UU.rebuild_repr_usage_link_with_types_observably.
Qed.

Theorem schedule_resolved_with_types_local :
  schedule_resolved_with_types_local_statement.
Proof. resolved_from STP.schedule_repr_usage_tables_with_types_local. Qed.

Theorem schedule_resolved_with_types_observably :
  schedule_resolved_with_types_observably_statement.
Proof.
  resolved_from STP.schedule_repr_usage_tables_with_types_observably.
Qed.

(* The form [_local]: the rebuild with types and changes of calling
   convention, for the tables of the schedule, refines the unit, and the
   form [_refines_cc] [thm] the rest (as in
   FlambdaReaperUnboxingRefinesClosuresScheduleTypesProofs.v). *)
Ltac sched_local thm :=
  hnf; intros;
  eapply URP.refines_observably_refines;
  [ | eapply thm; eassumption ];
  eapply TSR.schedule_cc_with_types_refines_observably_local; eassumption.

(* The form [_observably]: the form [_local] [thm] under the old premise
   on local fields. *)
Ltac sched_observably thm :=
  hnf; intros; eapply thm; try eassumption;
  eapply FP.old_premise_local_reads_used; eassumption.

Theorem schedule_resolved_least_with_types_local :
  schedule_resolved_least_with_types_local_statement.
Proof. sched_local rebuild_repr_resolved_least_with_types_refines_cc. Qed.

Theorem schedule_resolved_least_with_types_observably :
  schedule_resolved_least_with_types_observably_statement.
Proof. sched_observably schedule_resolved_least_with_types_local. Qed.

(* ======================================================================== *)
(* The calls in code with a use                                             *)
(* ======================================================================== *)

Lemma calls_unknown_used_live_of (T : tables) (F1 : facts) (e : expr) :
  live_calls (fun c => mem_node (Node_code_id c) (t_has_usage T)) e
  = live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e ->
  calls_unknown_used T F1 e <-> calls_unknown_live T F1 e.
Proof.
  intros E. unfold calls_unknown_used, calls_unknown_live.
  split; intros H ap f H1 H2 H3 H4; specialize (H ap f H1 H2 H3 H4);
    [ rewrite <- E | rewrite E ]; exact H.
Qed.

Theorem calls_unknown_used_live : calls_unknown_used_live_statement.
Proof.
  intros flag is_local u e T F1 Hs Hl.
  exact (calls_unknown_used_live_of T F1 e
           (PP.live_calls_used flag is_local u e T Hs Hl)).
Qed.

Theorem schedule_calls_unknown_used_live :
  schedule_calls_unknown_used_live_statement.
Proof.
  intros flag is_local u e T F1 Hs Hl.
  exact (calls_unknown_used_live_of T F1 e
           (CSP.schedule_live_calls_used flag is_local u e T Hs Hl)).
Qed.

(* [calls_unknown_live] from [calls_unknown_used] and the tables of the
   unit. *)
Ltac live_of_used :=
  match goal with
  | H : calls_unknown_used ?T ?F1 ?e,
    Hs : is_local_slots_only ?il,
    Hl : FlambdaReaperLeastSpec.least_solution ?il
           (traverse_unit ?flag ?u ?e) ?T
    |- calls_unknown_live ?T ?F1 ?e =>
    exact (proj1 (calls_unknown_used_live flag il u e T F1 Hs Hl) H)
  | H : calls_unknown_used ?T ?F1 ?e,
    Hs : is_local_slots_only ?il,
    Hl : FlambdaReaperScheduleSpec.schedule_solution ?il
           (traverse_unit ?flag ?u ?e) ?T
    |- calls_unknown_live ?T ?F1 ?e =>
    exact (proj1 (schedule_calls_unknown_used_live flag il u e T F1 Hs Hl) H)
  end.

(* The statement [thm] at the same arguments, the calls from those in
   code with a use. *)
Ltac used_from thm :=
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r;
  intros;
  apply (thm flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r);
  first [ match goal with H : ?P |- ?P => exact H end | live_of_used ].

Theorem rebuild_repr_used_with_types_local :
  rebuild_repr_used_with_types_local_statement.
Proof. used_from rebuild_repr_resolved_with_types_local. Qed.

Theorem rebuild_repr_used_with_types_observably :
  rebuild_repr_used_with_types_observably_statement.
Proof. used_from rebuild_repr_resolved_with_types_observably. Qed.

Theorem rebuild_repr_used_least_with_types_local :
  rebuild_repr_used_least_with_types_local_statement.
Proof. used_from rebuild_repr_resolved_least_with_types_local. Qed.

Theorem rebuild_repr_used_least_with_types_observably :
  rebuild_repr_used_least_with_types_observably_statement.
Proof. used_from rebuild_repr_resolved_least_with_types_observably. Qed.

Theorem schedule_used_with_types_local :
  schedule_used_with_types_local_statement.
Proof. used_from schedule_resolved_with_types_local. Qed.

Theorem schedule_used_with_types_observably :
  schedule_used_with_types_observably_statement.
Proof. used_from schedule_resolved_with_types_observably. Qed.

Theorem schedule_used_least_with_types_local :
  schedule_used_least_with_types_local_statement.
Proof. used_from schedule_resolved_least_with_types_local. Qed.

Theorem schedule_used_least_with_types_observably :
  schedule_used_least_with_types_observably_statement.
Proof. used_from schedule_resolved_least_with_types_observably. Qed.

(* ======================================================================== *)
(* The link from the tables of the unit                                     *)
(* ======================================================================== *)

Theorem used_run_link_of_tables : used_run_link_of_tables_statement.
Proof.
  intros flag is_local u e e1 T T1 cc up r Hslots Hfrag Hs Hlr Hcc Hres Hs1
    Hok Hw Hused.
  exact (resolved_run_link_of_tables flag is_local u e e1 T T1 cc up r
           Hslots Hfrag (proj2 Hs) Hlr Hcc Hres Hs1 Hok Hw
           (proj1 (schedule_calls_unknown_used_live flag is_local u e T _
                     Hslots Hs) Hused)).
Qed.

Theorem used_run_link_of_least_tables :
  used_run_link_of_least_tables_statement.
Proof.
  intros flag is_local u e e1 T T1 cc up r Hslots Hfrag Hl Hlr Hcc Hres Hl1
    Hok Hw Hused.
  exact (resolved_run_link_of_least_tables flag is_local u e e1 T T1 cc up r
           Hslots Hfrag (proj1 Hl) Hlr Hcc Hres Hl1 Hok Hw
           (proj1 (calls_unknown_used_live flag is_local u e T _ Hslots Hl)
              Hused)).
Qed.
