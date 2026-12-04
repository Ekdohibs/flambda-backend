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
(* The lemmas of the section [Mask] of
   FlambdaReaperUnboxingRefinesWithin13Proofs.v for the tables of the
   compiler's schedule. Nothing here needs review.

   The proofs there read of the tables only [mask_tables]: that they are
   closed, the chains of aliases (FlambdaReaperUnboxingRefinesWithin18Proofs.v),
   and the rules that concluded an alias of a witness or of a widget, or
   any source of either, with the tuples they read; none reads the guard
   of the rule. In least tables these come from the derivations
   (FlambdaReaperLeastProofs.alias_into, [any_source_into]); here the rule
   that concluded each tuple at a stage within the tables
   (FlambdaReaperScheduleProofs.reached_support) stands for the derivation
   ([sched_alias_into_ro], [sched_any_source_into_ro], [alias_of_witness],
   [witness_any_source]): [sched_mask_tables]. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec
  FlambdaReaperUnboxingRefinesWithin13Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin12ShapeProofs
  FlambdaReaperUnboxingRefinesWithin12ArgsProofs
  FlambdaReaperUnboxingRefinesWithin12KindsProofs
  FlambdaReaperScheduleProofs FlambdaReaperUnboxingRefinesWithin18Proofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin13Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W18P.
  Import FlambdaReaperUnboxingRefinesWithin18Proofs.
  Abbreviation sched_usages_chain := sched_usages_chain (only parsing).
  Abbreviation sched_sources_chain := sched_sources_chain (only parsing).
End W18P.
Module L2.
  Import FlambdaReaperLeastProofs.
  Abbreviation ro_alias := ro_alias (only parsing).
  Abbreviation ro_propagate := ro_propagate (only parsing).
  Abbreviation ro_if_any_source := ro_if_any_source (only parsing).
  Abbreviation ro_accessor := ro_accessor (only parsing).
  Abbreviation ro_parameter_to := ro_parameter_to (only parsing).
  Abbreviation ro_any_source := ro_any_source (only parsing).
  Abbreviation ro_zero_alloc := ro_zero_alloc (only parsing).
  Abbreviation ro_if_used := ro_if_used (only parsing).
  Abbreviation ro_use := ro_use (only parsing).
End L2.
Module SP.
  Import FlambdaReaperScheduleProofs.
  Abbreviation reached_support := reached_support (only parsing).
  Abbreviation reached_reading_field := reached_reading_field (only parsing).
End SP.

Local Abbreviation consts := Node_all_constants.
Local Abbreviation known := (Field_call_witness Known_arity_code_pointer).

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

Section Mask.

Variable F : facts.
Variable T : tables.
Hypothesis HL : schedule_solution (fun _ => false) F T.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation G := (graph_of_facts F).

Lemma sched_closed_m : closed (fun _ => false) G S.
Proof. exact (check_closed_sound _ _ T (proj2 HL)). Qed.

(* A local field is read by no rule: there is none. *)
Lemma no_reading_field (U : tables) (r : field) (x : node) :
  reached (fun _ => false) F U ->
  s_reading_field (solution_of_tables U) r x = true -> False.
Proof.
  intros HU H.
  destruct (SP.reached_reading_field _ F U r x HU H) as (b & _ & Hl).
  discriminate Hl.
Qed.

Section Read_only.

Variable x : node.
Variable f : field.
Variable base : node.
Variable if_any_source : bool.
Hypothesis Hro : LP.read_only F x f base if_any_source.

(* The rules that give [x] an alias, read off a stage: those that read the
   field [f] off [base], or the alias on any source of [base]. *)
Lemma sched_alias_into_ro (from : node) :
  s_alias S x from = true ->
  (∃ b : node, (b, f, from) ∈ f_constructor F ∧ s_usages S b base = true)
  ∨ (∃ bs : node,
       s_sources S base bs = true ∧ (bs, f, from) ∈ f_constructor F)
  ∨ (if_any_source = true ∧ s_any_source S base = true).
Proof.
  intros Hal.
  destruct (SP.reached_support _ F T (proj1 HL) (Atom_alias x from) Hal)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst;
    try (exfalso; eapply (no_reading_field V _ _ HV); eassumption);
    unfold_rels.
  - exfalso. eapply (L2.ro_alias _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L2.ro_propagate _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : (_, x, _) ∈ f_alias_if_any_source F |- _ =>
        destruct (L2.ro_if_any_source _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    right; right. split; [ reflexivity | ].
    match goal with
    | H : mem_node base (t_any_source V) = true |- _ =>
        exact (Hincl (Atom_any_source base) H)
    end.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L2.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    left. eexists. split; [ eassumption | ].
    match goal with
    | H : mem_pair ?b base (t_usages V) = true |- _ =>
        exact (Hincl (Atom_usages b base) H)
    end.
  - discriminate.
  - exfalso. eapply (L2.ro_parameter_to _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L2.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    right; left. eexists. split; [ | eassumption ].
    match goal with
    | H : mem_pair base ?bs (t_sources V) = true |- _ =>
        exact (Hincl (Atom_sources base bs) H)
    end.
  - discriminate.
  - exfalso. eapply (L2.ro_parameter_to _ _ _ _ _ Hro). eassumption.
Qed.

(* [x] has any source through an alias, or as [base] has. *)
Lemma sched_any_source_into_ro :
  s_any_source S x = true ->
  (∃ from : node, s_alias S x from = true ∧ s_any_source S from = true)
  ∨ s_any_source S base = true.
Proof.
  intros Has.
  destruct (SP.reached_support _ F T (proj1 HL) (Atom_any_source x) Has)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst; unfold_rels.
  - exfalso. eapply (L2.ro_any_source _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L2.ro_zero_alloc _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L2.ro_if_used _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : mem_pair x ?from (t_alias V) = true,
      H' : mem_node ?from (t_any_source V) = true |- _ =>
        left; exists from;
        exact (conj (Hincl (Atom_alias x from) H)
                 (Hincl (Atom_any_source from) H'))
    end.
  - exfalso. eapply (L2.ro_parameter_to _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L2.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    right.
    match goal with
    | H : mem_node base (t_any_source V) = true |- _ =>
        exact (Hincl (Atom_any_source base) H)
    end.
  - exfalso. eapply (L2.ro_use _ _ _ _ _ Hro). eassumption.
Qed.

End Read_only.

(* The rules alias [w] to [a] only. *)
Lemma alias_of_witness (w a from : node) :
  only_from F w a -> s_alias S w from = true -> from = a.
Proof.
  intros Ho Hd.
  destruct (SP.reached_support _ F T (proj1 HL) (Atom_alias w from) Hd)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst;
    try (exfalso; eapply (no_reading_field V _ _ HV); eassumption);
    cbn [graph_of_facts g_alias g_propagate g_alias_if_any_source
         g_accessor g_parameter] in *;
    try discriminate;
    match goal with
    | Ho : only_from F ?x _, H : In (?x, _) (f_alias F) |- _ =>
      exact (of_alias _ _ _ Ho _ H)
    | Ho : only_from F ?x _, H : In (_, ?x, _) (f_propagate F) |- _ =>
      exact (of_propagate _ _ _ Ho _ _ H)
    | Ho : only_from F ?x _, H : In (_, ?x, _) (f_alias_if_any_source F)
      |- _ =>
      exfalso; exact (of_if_any_source _ _ _ Ho _ _ H)
    | Ho : only_from F ?x _, H : In (?x, _, _) (f_accessor F) |- _ =>
      exfalso; exact (of_accessor _ _ _ Ho _ _ H)
    | Ho : only_from F ?x _, H : In (_, _, ?x) (f_parameter F) |- _ =>
      exfalso; exact (of_parameter_to _ _ _ Ho _ _ H)
    end.
Qed.

(* The rules give any source to [w] through an alias only. *)
Lemma witness_any_source (w a : node) :
  only_from F w a -> s_any_source S w = true ->
  ∃ from, s_alias S w from = true ∧ s_any_source S from = true.
Proof.
  intros Ho Ew.
  destruct (SP.reached_support _ F T (proj1 HL) (Atom_any_source w) Ew)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst; cbn [graph_of_facts g_any_source g_zero_alloc_source
    g_any_source_if_used g_parameter g_accessor g_use] in *;
    match goal with
    | H : In w (f_any_source F) |- _ =>
      exfalso; exact (of_any_source _ _ _ Ho H)
    | H : In w (f_zero_alloc_source F) |- _ =>
      exfalso; exact (of_zero_alloc _ _ _ Ho H)
    | H : In (_, w) (f_any_source_if_used F) |- _ =>
      exfalso; exact (of_if_used _ _ _ Ho _ H)
    | H : In (_, _, w) (f_parameter F) |- _ =>
      exfalso; exact (of_parameter_to _ _ _ Ho _ _ H)
    | H : In (w, _, _) (f_accessor F) |- _ =>
      exfalso; exact (of_accessor _ _ _ Ho _ _ H)
    | H : In (w, _) (f_use F) |- _ => exfalso; exact (of_use _ _ _ Ho _ H)
    | Hal : s_alias _ w ?f = true, Hf : s_any_source _ ?f = true |- _ =>
      exists f;
      exact (conj (Hincl (Atom_alias w f) Hal) (Hincl (Atom_any_source f) Hf))
    end.
Qed.

Lemma sched_mask_tables : mask_tables F T.
Proof.
  exact (conj sched_closed_m
           (conj (W18P.sched_usages_chain F T HL)
              (conj (W18P.sched_sources_chain F T HL)
                 (conj alias_of_witness
                    (conj witness_any_source
                       (conj sched_alias_into_ro sched_any_source_into_ro)))))).
Qed.

End Mask.

(* With [Auto], [dropped_masked] gives [dropped_reached] at every call. *)
Lemma sched_masked_reached (u : unit_interface) (e : expr) (T : tables) :
  schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL. exact (masked_reached_g u e T (sched_mask_tables _ T HL)).
Qed.

Lemma sched_masked_unused_reached (u : unit_interface) (e : expr)
    (T : tables) :
  schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_unused_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL.
  exact (masked_unused_reached_g u e T (sched_mask_tables _ T HL)).
Qed.
