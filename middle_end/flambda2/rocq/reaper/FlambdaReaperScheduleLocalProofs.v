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

(* The proofs of FlambdaReaperScheduleLocalSpec.v. The rules with the fix
   ([concludes_local]) are a relation of rules of
   FlambdaReaperScheduleProofs.v ([concludes_local_ok]): those of
   [concludes] and the rule of the fix, which concludes [has_usage]. The
   stages of the schedule with the fix are the stages of that relation
   ([reached_local_with], [reached_local_of_with]), and the lemmas of
   FlambdaReaperScheduleProofs.v stated of a relation of rules (its
   stages, [check_field_used_exact], [check_apply_widgets],
   [check_unboxed_reads]) give the lemmas and the checks here. The proofs
   of those lemmas invert the rules that concluded a tuple of [alias],
   [any_source], [sources], [usages], [field_used] or [reading_field], or
   go by an induction on the stages that reads only the conclusions of
   those relations, so that the rule of the fix adds no case to them.
   Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperScheduleLocalSpec.
From OxCamlFlambda2 Require FlambdaReaperSolutionProofs
  FlambdaReaperLeastProofs FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperScheduleSpec FlambdaReaperScheduleProofs
  FlambdaReaperLocalFieldsSpec.
Import ListNotations.

Module P.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_eq := field_eqb_eq (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
End P.

Module L.
  Import FlambdaReaperLeastProofs.
  Abbreviation add_new_in := add_new_in (only parsing).
  Abbreviation read_only := read_only (only parsing).
  Abbreviation traverse_widgets_read_only := traverse_widgets_read_only
    (only parsing).
  Abbreviation bound_once_reads_read_only := bound_once_reads_read_only
    (only parsing).
End L.

Module SP.
  Import FlambdaReaperScheduleProofs.
  Abbreviation step_sound := step_sound (only parsing).
  Abbreviation step_complete := step_complete (only parsing).
  Abbreviation step_keeps := step_keeps (only parsing).
  Abbreviation add_new_old := add_new_old (only parsing).
  Abbreviation add_new_new := add_new_new (only parsing).
  Abbreviation check_closed_of_fixpoints := check_closed_of_fixpoints
    (only parsing).
  Abbreviation rules_ok := rules_ok (only parsing).
  Abbreviation reached_with := reached_with (only parsing).
  Abbreviation reached_with_next := reached_with_next (only parsing).
  Abbreviation next_stage_with_incl := next_stage_with_incl (only parsing).
  Abbreviation next_stage_with_concludes := next_stage_with_concludes
    (only parsing).
  Abbreviation reached_with_support := reached_with_support (only parsing).
  Abbreviation reached_with_reading_field := reached_with_reading_field
    (only parsing).
  Abbreviation stage_with_ind := stage_with_ind (only parsing).
  Abbreviation field_used_exact_with := field_used_exact_with
    (only parsing).
  Abbreviation apply_widgets_with := apply_widgets_with (only parsing).
  Abbreviation unboxed_reads_with := unboxed_reads_with (only parsing).
  Abbreviation sched_has_source_allocation_with :=
    sched_has_source_allocation_with (only parsing).
  Abbreviation sched_sources_any_usage_with :=
    sched_sources_any_usage_with (only parsing).
  Abbreviation sched_usages_flow_with := sched_usages_flow_with
    (only parsing).
  Abbreviation sched_alias_into_with := sched_alias_into_with
    (only parsing).
  Abbreviation sched_any_source_into_with := sched_any_source_into_with
    (only parsing).
  Abbreviation sched_has_source_into_with := sched_has_source_into_with
    (only parsing).
End SP.

Module Conv.
  Import FlambdaReaperScheduleSpec.

(* A conclusion of the rules before the fix is one of the rules with it. *)
Lemma concludes_local_of (is_local : field -> bool) (G : graph)
    (first second : bool) (S : solution) (a : atom) :
  FlambdaReaperScheduleSpec.concludes is_local G first second S a ->
  concludes_local is_local G first second S a.
Proof.
  intros H. destruct H;
  [> eapply cnl_alias_input
  | eapply cnl_alias_propagate
  | eapply cnl_alias_if_any_source
  | eapply cnl_alias_constructor_usage
  | eapply cnl_alias_local_constructor_usage
  | eapply cnl_alias_parameter_usage
  | eapply cnl_alias_accessor_source
  | eapply cnl_alias_local_accessor_source
  | eapply cnl_alias_escaping_reading
  | eapply cnl_alias_argument_source
  | eapply cnl_has_usage_any
  | eapply cnl_has_usage_alias
  | eapply cnl_has_usage_accessor
  | eapply cnl_has_usage_argument
  | eapply cnl_has_source_any
  | eapply cnl_has_source_alias
  | eapply cnl_has_source_constructor
  | eapply cnl_has_source_function_slot
  | eapply cnl_has_source_parameter
  | eapply cnl_any_usage_use
  | eapply cnl_any_usage_alias
  | eapply cnl_any_usage_constructor
  | eapply cnl_any_usage_argument
  | eapply cnl_any_source_input
  | eapply cnl_any_source_zero_alloc
  | eapply cnl_any_source_if_used
  | eapply cnl_any_source_alias
  | eapply cnl_any_source_parameter
  | eapply cnl_any_source_accessor
  | eapply cnl_any_source_use
  | eapply cnl_any_usage_input
  | eapply cnl_usages_accessor
  | eapply cnl_usages_argument
  | eapply cnl_usages_alias
  | eapply cnl_sources_constructor
  | eapply cnl_sources_parameter
  | eapply cnl_sources_alias
  | eapply cnl_escaping_field_rule
  | eapply cnl_reading_field_rule
  | eapply cnl_field_used_any_usage
  | eapply cnl_field_used_usage
  | eapply cnl_field_used_reading
  | eapply cnl_field_used_local_source ];
  eassumption.
Qed.

(* A conclusion of the rules with the fix is one of the rules before it,
   or of the rule of the fix. *)
Lemma concludes_or_fix (is_local : field -> bool) (G : graph)
    (first second : bool) (S : solution) (a : atom) :
  concludes_local is_local G first second S a ->
  FlambdaReaperScheduleSpec.concludes is_local G first second S a
  ∨ ∃ (base : node) (relation : field) (to_ : node),
      a = Atom_has_usage base ∧ first = true
      ∧ s_any_source S base = true ∧ g_accessor G to_ relation base
      ∧ is_local relation = true.
Proof.
  intros H. destruct H;
  [> left; eapply cn_alias_input
  | left; eapply cn_alias_propagate
  | left; eapply cn_alias_if_any_source
  | left; eapply cn_alias_constructor_usage
  | left; eapply cn_alias_local_constructor_usage
  | left; eapply cn_alias_parameter_usage
  | left; eapply cn_alias_accessor_source
  | left; eapply cn_alias_local_accessor_source
  | left; eapply cn_alias_escaping_reading
  | left; eapply cn_alias_argument_source
  | left; eapply cn_has_usage_any
  | left; eapply cn_has_usage_alias
  | left; eapply cn_has_usage_accessor
  | left; eapply cn_has_usage_argument
  | left; eapply cn_has_source_any
  | left; eapply cn_has_source_alias
  | left; eapply cn_has_source_constructor
  | left; eapply cn_has_source_function_slot
  | left; eapply cn_has_source_parameter
  | left; eapply cn_any_usage_use
  | left; eapply cn_any_usage_alias
  | left; eapply cn_any_usage_constructor
  | left; eapply cn_any_usage_argument
  | left; eapply cn_any_source_input
  | left; eapply cn_any_source_zero_alloc
  | left; eapply cn_any_source_if_used
  | left; eapply cn_any_source_alias
  | left; eapply cn_any_source_parameter
  | left; eapply cn_any_source_accessor
  | left; eapply cn_any_source_use
  | left; eapply cn_any_usage_input
  | left; eapply cn_usages_accessor
  | left; eapply cn_usages_argument
  | left; eapply cn_usages_alias
  | left; eapply cn_sources_constructor
  | left; eapply cn_sources_parameter
  | left; eapply cn_sources_alias
  | left; eapply cn_escaping_field_rule
  | left; eapply cn_reading_field_rule
  | left; eapply cn_field_used_any_usage
  | left; eapply cn_field_used_usage
  | left; eapply cn_field_used_reading
  | left; eapply cn_field_used_local_source
  | right; do 3 eexists; repeat split; eassumption ];
  eassumption.
Qed.

End Conv.

(* The rules with the fix are a relation of rules of
   FlambdaReaperScheduleProofs.v: those before it and the rule of the
   fix. *)
Lemma concludes_local_ok : SP.rules_ok concludes_local.
Proof.
  split; [ exact Conv.concludes_local_of | exact Conv.concludes_or_fix ].
Qed.

Lemma reached_local_with (is_local : field -> bool) (F : facts)
    (U : tables) :
  reached_local is_local F U -> SP.reached_with concludes_local is_local F U.
Proof.
  induction 1 as [ | first second U U' _ IH Hn ]; [ constructor | ].
  exact (SP.reached_with_next _ _ _ first second U U' IH Hn).
Qed.

Lemma reached_local_of_with (is_local : field -> bool) (F : facts)
    (U : tables) :
  SP.reached_with concludes_local is_local F U -> reached_local is_local F U.
Proof.
  induction 1 as [ | first second U U' _ IH Hn ]; [ constructor | ].
  exact (reached_local_next _ _ first second U U' IH Hn).
Qed.

(* ======================================================================== *)
(* The stages                                                               *)
(* ======================================================================== *)

Lemma holds_empty (a : atom) :
  holds (solution_of_tables empty_tables) a = false.
Proof. destruct a; reflexivity. Qed.

Lemma next_stage_incl (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) (a : atom) :
  next_stage_local is_local F first second U U' ->
  holds (solution_of_tables U) a = true ->
  holds (solution_of_tables U') a = true.
Proof.
  exact (SP.next_stage_with_incl concludes_local is_local F first second U
           U' a).
Qed.

Lemma next_stage_concludes (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) (a : atom) :
  next_stage_local is_local F first second U U' ->
  concludes_local is_local (graph_of_facts F) first second
    (solution_of_tables U) a ->
  holds (solution_of_tables U') a = true.
Proof.
  exact (SP.next_stage_with_concludes concludes_local is_local F first
           second U U' a).
Qed.

(* Each tuple of a stage is concluded at a stage before, within it. *)
Lemma reached_support (is_local : field -> bool) (F : facts) (U : tables) :
  reached_local is_local F U ->
  ∀ a : atom,
    holds (solution_of_tables U) a = true ->
    ∃ (first second : bool) (V : tables),
      reached_local is_local F V
      ∧ (∀ b : atom,
           holds (solution_of_tables V) b = true ->
           holds (solution_of_tables U) b = true)
      ∧ concludes_local is_local (graph_of_facts F) first second
          (solution_of_tables V) a.
Proof.
  intros HU a Ha.
  destruct (SP.reached_with_support concludes_local is_local F U
              (reached_local_with _ _ _ HU) a Ha)
    as (f & s & V & HV & Hincl & Hc).
  exists f, s, V.
  exact (conj (reached_local_of_with _ _ _ HV) (conj Hincl Hc)).
Qed.

(* A local field is read only off a node with any source, by a read of
   a local field. *)
Lemma reached_reading_field (is_local : field -> bool) (F : facts)
    (U : tables) (relation : field) (x : node) :
  reached_local is_local F U ->
  mem_field_node relation x (t_reading_field U) = true ->
  ∃ base : node, (x, relation, base) ∈ f_accessor F
                 ∧ is_local relation = true.
Proof.
  intros HU.
  exact (SP.reached_with_reading_field concludes_local concludes_local_ok
           is_local F U relation x (reached_local_with _ _ _ HU)).
Qed.

(* An induction on the stages that end within [T]. *)
Lemma stage_ind (is_local : field -> bool) (F : facts) (T : tables)
    (Pr : atom -> Prop) :
  (∀ (first second : bool) (U : tables) (a : atom),
     reached_local is_local F U ->
     (∀ b : atom,
        holds (solution_of_tables U) b = true ->
        holds (solution_of_tables T) b = true) ->
     (∀ b : atom, holds (solution_of_tables U) b = true -> Pr b) ->
     concludes_local is_local (graph_of_facts F) first second
       (solution_of_tables U) a ->
     Pr a) ->
  reached_local is_local F T ->
  ∀ a : atom, holds (solution_of_tables T) a = true -> Pr a.
Proof.
  intros Hstep HT.
  apply (SP.stage_with_ind concludes_local is_local F T Pr);
    [ | exact (reached_local_with _ _ _ HT) ].
  intros first second U a HU.
  exact (Hstep first second U a (reached_local_of_with _ _ _ HU)).
Qed.

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

(* Each tuple of [field_of_constructor_is_used] is concluded at a stage
   by one of the four rules of the post-processing, from tuples that the
   tables keep: the test of that rule finds them. *)
Theorem schedule_local_field_used_exact :
  schedule_local_field_used_exact_statement.
Proof.
  intros is_local F T [Hreach _].
  exact (SP.field_used_exact_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach)).
Qed.

(* Two nodes read off one node with the field of known arity, each only
   read into, have the same [any_source] and the same [sources], at each
   stage. *)
Theorem schedule_local_apply_widgets :
  schedule_local_apply_widgets_statement.
Proof.
  intros is_local F T Hslots [Hreach _] Hcheck.
  exact (SP.apply_widgets_with concludes_local concludes_local_ok is_local
           F T Hslots (reached_local_with _ _ _ Hreach) Hcheck).
Qed.

Section Flow.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hreach : reached_local is_local F T.
Hypothesis Hclosed : check_closed is_local F T = true.

(* A node with a source has any source, or a source that has a source:
   each rule that gives a node a source gives it one of its own, or
   carries one along an alias, or gives it any source. *)
Lemma sched_has_source_allocation (x : node) :
  mem_node x (t_has_source T) = true ->
  mem_node x (t_any_source T) = true
  ∨ ∃ s : node,
      mem_pair x s (t_sources T) = true ∧ mem_node s (t_has_source T) = true.
Proof.
  exact (SP.sched_has_source_allocation_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach) Hclosed x).
Qed.

(* [any_usage] goes back along the aliases that carry a source. *)
Lemma sched_sources_any_usage (y s : node) :
  mem_pair y s (t_sources T) = true ->
  mem_node y (t_any_usage T) = true -> mem_node s (t_any_usage T) = true.
Proof.
  exact (SP.sched_sources_any_usage_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach) Hclosed y s).
Qed.

(* What [usages b u] says: [u] is reached_local from [b] along aliases, so
   that it has any source if [b] has, and the sources of [b] otherwise. *)
Lemma sched_usages_flow (b u : node) :
  mem_pair b u (t_usages T) = true ->
  (mem_node b (t_any_source T) = true -> mem_node u (t_any_source T) = true)
  ∧ ∀ s : node,
      mem_pair b s (t_sources T) = true ->
      mem_node u (t_any_source T) = true ∨ mem_pair u s (t_sources T) = true.
Proof.
  exact (SP.sched_usages_flow_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach) Hclosed b u).
Qed.

Section Read_only.

Variable x : node.
Variable f : field.
Variable y : node.
Hypothesis Hro : L.read_only F x f y false.
Hypothesis Hnot_local : is_local f = false.

(* The rules that give [x] an alias: the two that read the field [f]
   off [y], through a constructor that [y] is a use of or a source of
   [y]. *)
Lemma sched_alias_into (from : node) :
  mem_pair x from (t_alias T) = true ->
  (∃ b : node,
     (b, f, from) ∈ f_constructor F ∧ mem_pair b y (t_usages T) = true)
  ∨ (∃ bs : node,
       mem_pair y bs (t_sources T) = true ∧ (bs, f, from) ∈ f_constructor F).
Proof.
  exact (SP.sched_alias_into_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach) x f y Hro
           Hnot_local from).
Qed.

(* [x] has any source through an alias, or as [y] has. *)
Lemma sched_any_source_into :
  mem_node x (t_any_source T) = true ->
  (∃ from : node,
     mem_pair x from (t_alias T) = true
     ∧ mem_node from (t_any_source T) = true)
  ∨ mem_node y (t_any_source T) = true.
Proof.
  exact (SP.sched_any_source_into_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach) x f y Hro).
Qed.

(* [x] has a source if it has any, or through an alias. *)
Lemma sched_has_source_into :
  mem_node x (t_has_source T) = true ->
  mem_node x (t_any_source T) = true
  ∨ ∃ from : node,
      mem_pair x from (t_alias T) = true
      ∧ mem_node from (t_has_source T) = true.
Proof.
  exact (SP.sched_has_source_into_with concludes_local concludes_local_ok
           is_local F T (reached_local_with _ _ _ Hreach) x f y Hro).
Qed.

End Read_only.

End Flow.

(* A read [x] of a node [y] that the allocation [a] to unbox dominates:
   [y] has no [any_usage], as [a] would have it; and the source of [x]
   comes, through the one alias the read gives it, from a field [f] of
   an allocation that [y] may come from, which is [a], the one source of
   [y] that has a source. The proof of
   FlambdaReaperLeastProofs.least_unboxed_reads, with the rules that
   concluded each tuple at a stage of the schedule in place of its
   derivation. *)
Theorem schedule_local_unboxed_reads :
  schedule_local_unboxed_reads_statement.
Proof.
  intros is_local F T cannot_change max_unbox_size lambda_lifting
    [Hreach Hcl] Hcheck.
  exact (SP.unboxed_reads_with concludes_local concludes_local_ok is_local F
           T cannot_change max_unbox_size lambda_lifting
           (reached_local_with _ _ _ Hreach) (proj1 (andb_prop _ _ Hcl))
           Hcheck).
Qed.

(* ======================================================================== *)
(* The run of the compiler's schedule with the fix                          *)
(* ======================================================================== *)

(* A step of [inflate_local] adds only conclusions of the rules with the
   fix of both priorities on the tuples so far: those of [inflate], and
   the [has_usage] of the rule of the fix. *)
Lemma step_local_sound (is_local : field -> bool) (F : facts) (U : tables)
    (a : atom) :
  holds (solution_of_tables (step_local is_local F U U)) a = true ->
  holds (solution_of_tables U) a = true
  ∨ concludes_local is_local (graph_of_facts F) true true
      (solution_of_tables U) a.
Proof.
  intros Ha.
  assert (Hbase : ∀ b : atom,
            holds (solution_of_tables (step is_local F U U)) b = true ->
            holds (solution_of_tables U) b = true
            ∨ concludes_local is_local (graph_of_facts F) true true
                (solution_of_tables U) b).
  { intros b Hb.
    destruct (SP.step_sound is_local F U b Hb) as [H | H];
      [ left; exact H
      | right; exact (Conv.concludes_local_of _ _ _ _ _ _ H) ]. }
  destruct a; try (apply Hbase; exact Ha).
  cbn [holds solution_of_tables s_has_usage step_local t_has_usage] in Ha.
  apply P.mem_node_In in Ha. apply L.add_new_in in Ha as [Ha | Ha].
  - apply Hbase. cbn [holds solution_of_tables s_has_usage].
    apply P.mem_node_In. exact Ha.
  - right. unfold new_has_usage_local in Ha.
    apply in_flat_map in Ha as ([[to_ relation] base] & Hacc & Hx).
    destruct (mem_node base (t_any_source U) && is_local relation) eqn:E;
      [ | destruct Hx ].
    cbn [when] in Hx. destruct Hx as [<- | []].
    apply andb_true_iff in E as [Has Hl].
    eapply cnl_has_usage_local_reading;
      [ reflexivity | exact Has | exact Hacc | exact Hl ].
Qed.

Lemma step_local_keeps (is_local : field -> bool) (F : facts) (U : tables)
    (a : atom) :
  holds (solution_of_tables U) a = true ->
  holds (solution_of_tables (step_local is_local F U U)) a = true.
Proof.
  intros Ha. pose proof (SP.step_keeps is_local F U a Ha) as H.
  destruct a; try exact H.
  cbn [holds solution_of_tables s_has_usage step_local t_has_usage].
  apply P.mem_node_In. apply SP.add_new_old. apply P.mem_node_In. exact H.
Qed.

(* A step of [inflate_local] adds every conclusion of the rules with the
   fix of both priorities. *)
Lemma step_local_complete (is_local : field -> bool) (F : facts)
    (U : tables) (a : atom) :
  concludes_local is_local (graph_of_facts F) true true
    (solution_of_tables U) a ->
  holds (solution_of_tables (step_local is_local F U U)) a = true.
Proof.
  intros Hc.
  destruct (Conv.concludes_or_fix _ _ _ _ _ _ Hc)
    as [H | (base & relation & to_ & -> & _ & Has & Hacc & Hl)].
  - pose proof (SP.step_complete is_local F U a H) as Ha.
    destruct a; try exact Ha.
    cbn [holds solution_of_tables s_has_usage step_local t_has_usage].
    apply P.mem_node_In. apply SP.add_new_old. apply P.mem_node_In.
    exact Ha.
  - cbn [holds solution_of_tables s_has_usage step_local t_has_usage].
    apply P.mem_node_In. apply SP.add_new_new; [ exact P.node_eqb_eq | ].
    unfold new_has_usage_local. apply in_flat_map.
    exists (to_, relation, base). split; [ exact Hacc | ].
    change (mem_node base (t_any_source U) = true) in Has.
    rewrite Has, Hl. left. reflexivity.
Qed.

Lemma next_stage_step_local (is_local : field -> bool) (F : facts)
    (U : tables) :
  next_stage_local is_local F true true U (step_local is_local F U U).
Proof.
  intros a. split.
  - apply step_local_sound.
  - intros [Ha | Ha]; [ exact (step_local_keeps _ _ _ _ Ha) | ].
    exact (step_local_complete _ _ _ _ Ha).
Qed.

Lemma inflate_local_reached (is_local : field -> bool) (F : facts)
    (fuel : nat) (T : tables) :
  reached_local is_local F T ->
  reached_local is_local F (inflate_local is_local F fuel T).
Proof.
  revert T. induction fuel as [ | fuel IH]; intros T HT; cbn [inflate_local];
    [ exact HT | ].
  destruct (Nat.eqb _ _); [ exact HT | ].
  apply IH.
  exact (reached_local_next _ _ true true T _ HT
           (next_stage_step_local _ _ T)).
Qed.

Theorem inflate_local_schedule : inflate_local_schedule_statement.
Proof.
  intros is_local F fuel Hclosed. split; [ | exact Hclosed ].
  apply inflate_local_reached. apply reached_local_empty.
Qed.

(* Tables to which a step of either priority adds nothing pass
   [check_closed_local]: [check_closed] by the rules before the fix, and
   the check of the fix by its rule. *)
Lemma check_closed_local_of_fixpoints (is_local : field -> bool)
    (F : facts) (U : tables) :
  (∀ a : atom,
     concludes_local is_local (graph_of_facts F) true false
       (solution_of_tables U) a ->
     holds (solution_of_tables U) a = true) ->
  (∀ a : atom,
     concludes_local is_local (graph_of_facts F) false true
       (solution_of_tables U) a ->
     holds (solution_of_tables U) a = true) ->
  check_closed_local is_local F U = true.
Proof.
  intros Hf Hs. unfold check_closed_local. apply andb_true_iff. split.
  - apply SP.check_closed_of_fixpoints.
    + intros a Ha. apply Hf. exact (Conv.concludes_local_of _ _ _ _ _ _ Ha).
    + intros a Ha. apply Hs. exact (Conv.concludes_local_of _ _ _ _ _ _ Ha).
  - unfold check_local_reads_used. apply forallb_forall.
    intros [[to_ relation] base] Hin. cbv beta iota.
    destruct (mem_node base (t_any_source U) && is_local relation) eqn:E;
      [ cbn [negb orb] | reflexivity ].
    apply andb_true_iff in E as [Has Hl].
    apply (Hf (Atom_has_usage base)).
    eapply cnl_has_usage_local_reading;
      [ reflexivity | exact Has | exact Hin | exact Hl ].
Qed.

Lemma saturation_local_reached (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) :
  saturation_local is_local F first second U U' ->
  reached_local is_local F U -> reached_local is_local F U'.
Proof.
  induction 1 as [ U Hn | U U' U'' Hn _ IH ]; intros HU; [ exact HU | ].
  apply IH. exact (reached_local_next _ _ _ _ _ _ HU Hn).
Qed.

Theorem make_schedule_local_solution :
  make_schedule_local_solution_statement.
Proof.
  intros is_local F T Hrun.
  assert (H : ∀ U U', schedule_run_local is_local F U U' ->
                      reached_local is_local F U ->
                      schedule_solution_local is_local F U').
  { induction 1 as [ U Hf Hs | U U1 U2 U' H1 H2 _ IH ]; intros HU.
    - split; [ exact HU | ].
      apply check_closed_local_of_fixpoints.
      + intros a Ha. exact (next_stage_concludes _ _ _ _ _ _ _ Hf Ha).
      + intros a Ha. exact (next_stage_concludes _ _ _ _ _ _ _ Hs Ha).
    - apply IH. apply (saturation_local_reached _ _ _ _ _ _ H2).
      exact (saturation_local_reached _ _ _ _ _ _ H1 HU). }
  exact (H _ _ Hrun (reached_local_empty is_local F)).
Qed.

(* ======================================================================== *)
(* The statements of the rebuild with local fields                         *)
(* ======================================================================== *)

Lemma schedule_local_checks (is_local : field -> bool) (F : facts)
    (T : tables) :
  schedule_solution_local is_local F T ->
  check_closed is_local F T = true
  ∧ check_local_reads_used is_local F T = true.
Proof. intros [_ H]. apply andb_true_iff. exact H. Qed.

Theorem schedule_rebuild_refines_observably_local :
  schedule_rebuild_refines_observably_local_statement.
Proof.
  intros flag is_local u e T preserve_direct_calls Hslots Hfrag Hstatic
    Hkinded Hwf Hexits Hsched.
  destruct (schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  exact (FlambdaReaperRebuildProofs.rebuild_refines_observably_local flag
           is_local u e T preserve_direct_calls Hslots Hfrag Hstatic Hkinded
           Hwf Hexits Hclosed Hlrs
           (schedule_local_field_used_exact _ _ _ Hsched)).
Qed.

Theorem schedule_rebuild_cc_refines_observably_local :
  schedule_rebuild_cc_refines_observably_local_statement.
Proof.
  intros flag is_local u e T preserve_direct_calls Hslots Hfrag Hstatic
    Hkinded Hwf Hexits Hsched Hwidgets.
  destruct (schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  exact (FlambdaReaperCallingConventionsProofs
         .rebuild_cc_refines_observably_local flag is_local u e T
           (derive_cannot_change (traverse_unit flag u e) T)
           preserve_direct_calls Hslots Hfrag Hstatic Hkinded Hwf Hexits
           Hclosed Hlrs (schedule_local_field_used_exact _ _ _ Hsched)
           (proj1
              (FlambdaReaperCallingConventionsProofs.derive_cannot_change_least
                 _ _))
           (schedule_local_apply_widgets _ _ _ Hslots Hsched Hwidgets)).
Qed.

Theorem schedule_rebuild_unbox_refines_observably_local :
  schedule_rebuild_unbox_refines_observably_local_statement.
Proof.
  intros flag is_local u e T max_unbox_size lambda_lifting
    preserve_direct_calls Hslots Hfrag Hstatic Hkinded Hwf Hexits Hsched
    Hunboxing Hreads.
  destruct (schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  exact (FlambdaReaperUnboxingRefinesProofs
         .rebuild_unbox_refines_observably_local flag is_local u e T
           (derive_cannot_change (traverse_unit flag u e) T)
           (derive_dominated T)
           (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
              lambda_lifting)
           preserve_direct_calls Hslots Hfrag Hstatic Hkinded Hwf Hexits
           Hclosed Hlrs (schedule_local_field_used_exact _ _ _ Hsched)
           Hunboxing
           (schedule_local_unboxed_reads _ _ _ _ _ _ Hsched Hreads)).
Qed.

(* With [Auto], the traversal passes the check of the graph. *)
Theorem schedule_rebuild_cc_auto_refines_observably_local :
  schedule_rebuild_cc_auto_refines_observably_local_statement.
Proof.
  intros is_local u e T preserve_direct_calls Hslots Hfrag Hstatic Hkinded
    Hwf Hexits Hsched.
  exact (schedule_rebuild_cc_refines_observably_local Auto is_local u e T
           preserve_direct_calls Hslots Hfrag Hstatic Hkinded Hwf Hexits
           Hsched (L.traverse_widgets_read_only u e)).
Qed.

(* A unit that binds each variable once passes the check of the graph. *)
Theorem schedule_rebuild_unbox_bound_once_observably_local :
  schedule_rebuild_unbox_bound_once_observably_local_statement.
Proof.
  intros flag is_local u e T max_unbox_size lambda_lifting
    preserve_direct_calls Hslots Hfrag Hstatic Hkinded Hwf Hexits Hbound
    Hsched Hunboxing.
  apply (schedule_rebuild_unbox_refines_observably_local flag is_local);
    auto.
  exact (L.bound_once_reads_read_only flag is_local u e T _ Hslots Hbound
           (proj1 (schedule_local_checks is_local _ T Hsched)) Hunboxing).
Qed.

(* ======================================================================== *)
(* The units with local fields                                              *)
(* ======================================================================== *)

Lemma local_slot_only : is_local_slots_only LocalSlotCounterexample.is_local.
Proof.
  intros f Hf. unfold LocalSlotCounterexample.is_local in Hf.
  apply P.field_eqb_eq in Hf. subst f. left. exists 60%positive.
  reflexivity.
Qed.

(* The checks of each unit, as one test. *)
Definition local_example_ok (e : expr) : bool :=
  let F := traverse_unit Never LocalSlotCounterexample.interface e in
  check_closed_local LocalSlotCounterexample.is_local F
    (inflate_local LocalSlotCounterexample.is_local F 100 empty_tables)
  && in_flow_fragment e && any_kind_arguments e && results_kinded [] [] e
  && well_formed_unit LocalSlotCounterexample.interface e
  && exits_one_value LocalSlotCounterexample.interface e.

Lemma local_example_ok_spec (e : expr) :
  local_example_ok e = true ->
  let F := traverse_unit Never LocalSlotCounterexample.interface e in
  check_closed_local LocalSlotCounterexample.is_local F
    (inflate_local LocalSlotCounterexample.is_local F 100 empty_tables)
  = true
  ∧ in_flow_fragment e = true ∧ any_kind_arguments e = true
  ∧ results_kinded [] [] e = true
  ∧ well_formed_unit LocalSlotCounterexample.interface e = true
  ∧ exits_one_value LocalSlotCounterexample.interface e = true.
Proof.
  unfold local_example_ok. cbv zeta. intros H.
  apply andb_true_iff in H as [H H6]. apply andb_true_iff in H as [H H5].
  apply andb_true_iff in H as [H H4]. apply andb_true_iff in H as [H H3].
  apply andb_true_iff in H as [H1 H2].
  auto 7.
Qed.

Lemma local_examples_ok :
  forallb local_example_ok
    [LocalSlotCounterexample.unit_expr;
     FlambdaReaperLocalFieldsSpec.NestedSlot.unit_expr]
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem schedule_local_examples : schedule_local_examples_statement.
Proof.
  intros e He.
  pose proof local_examples_ok as H. rewrite forallb_forall in H.
  destruct (local_example_ok_spec e (H e He))
    as (Hcl & Hfrag & Hany & Hrk & Hwf & Hexits).
  cbv zeta in Hcl |- *.
  assert (Hs : schedule_solution_local LocalSlotCounterexample.is_local
                 (traverse_unit Never LocalSlotCounterexample.interface e)
                 (inflate_local LocalSlotCounterexample.is_local
                    (traverse_unit Never LocalSlotCounterexample.interface e)
                    100 empty_tables)).
  { split; [ | exact Hcl ].
    apply inflate_local_reached. apply reached_local_empty. }
  split; [ exact Hs | ].
  intros b.
  exact (schedule_rebuild_refines_observably_local Never
           LocalSlotCounterexample.is_local LocalSlotCounterexample.interface
           e _ b local_slot_only Hfrag Hany Hrk Hwf Hexits Hs).
Qed.
