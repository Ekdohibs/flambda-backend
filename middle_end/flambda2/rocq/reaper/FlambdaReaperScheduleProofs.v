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

(* The proofs of FlambdaReaperScheduleSpec.v. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperSolutionProofs
  FlambdaReaperLeastProofs FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperUnboxingRefinesProofs.
Import ListNotations.

Module P.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_refl := node_eqb_refl (only parsing).
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation field_eqb_eq := field_eqb_eq (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
  Abbreviation mem_pair_In := mem_pair_In (only parsing).
  Abbreviation mem_field_node_In := mem_field_node_In (only parsing).
  Abbreviation mem_node_field_In := mem_node_field_In (only parsing).
  Abbreviation check_closed_sound := check_closed_sound (only parsing).
End P.

Module L.
  Import FlambdaReaperLeastProofs.
  Abbreviation add_new_in := add_new_in (only parsing).
  Abbreviation read_only := read_only (only parsing).
  Abbreviation ro_alias := ro_alias (only parsing).
  Abbreviation ro_propagate := ro_propagate (only parsing).
  Abbreviation ro_if_any_source := ro_if_any_source (only parsing).
  Abbreviation ro_accessor := ro_accessor (only parsing).
  Abbreviation ro_parameter_to := ro_parameter_to (only parsing).
  Abbreviation ro_parameter_base := ro_parameter_base (only parsing).
  Abbreviation ro_constructor := ro_constructor (only parsing).
  Abbreviation ro_any_source := ro_any_source (only parsing).
  Abbreviation ro_zero_alloc := ro_zero_alloc (only parsing).
  Abbreviation ro_if_used := ro_if_used (only parsing).
  Abbreviation ro_use := ro_use (only parsing).
  Abbreviation only_read_into_read_only := only_read_into_read_only
    (only parsing).
  Abbreviation dominated_spec := dominated_spec (only parsing).
  Abbreviation to_unbox_no_any_usage := to_unbox_no_any_usage
    (only parsing).
  Abbreviation single_field_source_found := single_field_source_found
    (only parsing).
  Abbreviation traverse_widgets_read_only := traverse_widgets_read_only
    (only parsing).
  Abbreviation bound_once_reads_read_only := bound_once_reads_read_only
    (only parsing).
End L.

(* The relations of the graph and of the solution, as the lists of the
   facts and the tables. *)
Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* For each tuple of the tables in the context, its membership of the
   list. *)
Ltac add_mems :=
  repeat match goal with
  | Hm : mem_node ?n ?l = true |- _ =>
      lazymatch goal with
      | _ : n ∈ l |- _ => fail
      | _ => pose proof (proj1 (P.mem_node_In n l) Hm)
      end
  | Hm : mem_pair ?n ?m ?l = true |- _ =>
      lazymatch goal with
      | _ : (n, m) ∈ l |- _ => fail
      | _ => pose proof (proj1 (P.mem_pair_In n m l) Hm)
      end
  | Hm : mem_field_node ?f ?n ?l = true |- _ =>
      lazymatch goal with
      | _ : (f, n) ∈ l |- _ => fail
      | _ => pose proof (proj1 (P.mem_field_node_In f n l) Hm)
      end
  | Hm : mem_node_field ?n ?f ?l = true |- _ =>
      lazymatch goal with
      | _ : (n, f) ∈ l |- _ => fail
      | _ => pose proof (proj1 (P.mem_node_field_In n f l) Hm)
      end
  end.

(* ======================================================================== *)
(* The stages                                                               *)
(* ======================================================================== *)

Lemma holds_empty (a : atom) :
  holds (solution_of_tables empty_tables) a = false.
Proof. destruct a; reflexivity. Qed.

(* ======================================================================== *)
(* The stages of a relation of rules                                        *)
(* ======================================================================== *)

(* A relation of rules: what the rules conclude from the tuples of a
   solution, with the priorities selected, the guards read off it. *)
Definition rules : Type :=
  (field -> bool) -> graph -> bool -> bool -> solution -> atom -> Prop.

(* What the rule of the fix of local fields concludes: [has_usage] of a
   node with any source off which a local field is read, a rule [let$]
   with no guard. *)
Definition fix_conclusion (is_local : field -> bool) (G : graph)
    (first : bool) (S : solution) (a : atom) : Prop :=
  ∃ (base : node) (relation : field) (to_ : node),
    a = Atom_has_usage base ∧ first = true
    ∧ s_any_source S base = true ∧ g_accessor G to_ relation base
    ∧ is_local relation = true.

(* The relations of rules that the lemmas below are stated of: those with
   every rule of [concludes] and no other rule than the rule of the fix.
   [concludes] is one ([concludes_ok]), and so is the relation of the
   rules with the fix (FlambdaReaperScheduleLocalSpec.concludes_local). *)
Record rules_ok (C : rules) : Prop := {
  rules_of : ∀ is_local G first second S a,
    concludes is_local G first second S a -> C is_local G first second S a;
  rules_cases : ∀ is_local G first second S a,
    C is_local G first second S a ->
    concludes is_local G first second S a
    ∨ fix_conclusion is_local G first S a
}.

(* [next_stage] and [reached] for the rules of [C]. *)
Definition next_stage_with (C : rules) (is_local : field -> bool)
    (F : facts) (first second : bool) (U U' : tables) : Prop :=
  ∀ a : atom,
    holds (solution_of_tables U') a = true
    <-> holds (solution_of_tables U) a = true
        ∨ C is_local (graph_of_facts F) first second
            (solution_of_tables U) a.

Inductive reached_with (C : rules) (is_local : field -> bool) (F : facts)
    : tables -> Prop :=
  | reached_with_empty : reached_with C is_local F empty_tables
  | reached_with_next : ∀ (first second : bool) (U U' : tables),
      reached_with C is_local F U ->
      next_stage_with C is_local F first second U U' ->
      reached_with C is_local F U'.

(* The rule of [C] that concluded [Hc], a tuple other than a [has_usage]:
   one of [concludes], whose cases [inversion] gives. *)
Ltac invert_rule HC Hc :=
  let H := fresh "Hcn" in
  destruct (rules_cases _ HC _ _ _ _ _ _ Hc) as [H | (? & ? & ? & ? & _)];
  [ inversion H | discriminate ].

(* The rule of [C] that concluded [Hc]: one of [concludes], by cases, or
   the rule of the fix, of a [has_usage], the last goal. *)
Ltac destruct_rule HC Hc :=
  let H := fresh "Hcn" in
  destruct (rules_cases _ HC _ _ _ _ _ _ Hc) as [H | (? & ? & ? & -> & _)];
  [ clear Hc; destruct H | ].

Lemma next_stage_with_incl (C : rules) (is_local : field -> bool)
    (F : facts) (first second : bool) (U U' : tables) (a : atom) :
  next_stage_with C is_local F first second U U' ->
  holds (solution_of_tables U) a = true ->
  holds (solution_of_tables U') a = true.
Proof. intros Hn Ha. apply (proj2 (Hn a)). left. exact Ha. Qed.

Lemma next_stage_with_concludes (C : rules) (is_local : field -> bool)
    (F : facts) (first second : bool) (U U' : tables) (a : atom) :
  next_stage_with C is_local F first second U U' ->
  C is_local (graph_of_facts F) first second (solution_of_tables U) a ->
  holds (solution_of_tables U') a = true.
Proof. intros Hn Ha. apply (proj2 (Hn a)). right. exact Ha. Qed.

(* Each tuple of a stage is concluded at a stage before, within it. *)
Lemma reached_with_support (C : rules) (is_local : field -> bool)
    (F : facts) (U : tables) :
  reached_with C is_local F U ->
  ∀ a : atom,
    holds (solution_of_tables U) a = true ->
    ∃ (first second : bool) (V : tables),
      reached_with C is_local F V
      ∧ (∀ b : atom,
           holds (solution_of_tables V) b = true ->
           holds (solution_of_tables U) b = true)
      ∧ C is_local (graph_of_facts F) first second
          (solution_of_tables V) a.
Proof.
  induction 1 as [ | first second U U' HU IH Hn]; intros a Ha.
  - rewrite holds_empty in Ha. discriminate.
  - apply (proj1 (Hn a)) in Ha as [Ha | Ha].
    + destruct (IH a Ha) as (f & s & V & HV & Hincl & Hc).
      exists f, s, V. split; [ exact HV | split; [ | exact Hc ] ].
      intros b Hb.
      exact (next_stage_with_incl _ _ _ _ _ _ _ _ Hn (Hincl b Hb)).
    + exists first, second, U. split; [ exact HU | split; [ | exact Ha ] ].
      intros b Hb. exact (next_stage_with_incl _ _ _ _ _ _ _ _ Hn Hb).
Qed.

(* A local field is read only off a node with any source, by a read of
   a local field. *)
Lemma reached_with_reading_field (C : rules) (HC : rules_ok C)
    (is_local : field -> bool) (F : facts) (U : tables) (relation : field)
    (x : node) :
  reached_with C is_local F U ->
  mem_field_node relation x (t_reading_field U) = true ->
  ∃ base : node, (x, relation, base) ∈ f_accessor F
                 ∧ is_local relation = true.
Proof.
  intros HU Hin.
  destruct (reached_with_support C is_local F U HU
              (Atom_reading_field relation x) Hin) as (f & s & V & _ & _ & Hc).
  invert_rule HC Hc; subst; unfold_rels. eauto.
Qed.

(* An induction on the stages that end within [T]. *)
Lemma stage_with_ind (C : rules) (is_local : field -> bool) (F : facts)
    (T : tables) (Pr : atom -> Prop) :
  (∀ (first second : bool) (U : tables) (a : atom),
     reached_with C is_local F U ->
     (∀ b : atom,
        holds (solution_of_tables U) b = true ->
        holds (solution_of_tables T) b = true) ->
     (∀ b : atom, holds (solution_of_tables U) b = true -> Pr b) ->
     C is_local (graph_of_facts F) first second (solution_of_tables U) a ->
     Pr a) ->
  reached_with C is_local F T ->
  ∀ a : atom, holds (solution_of_tables T) a = true -> Pr a.
Proof.
  intros Hstep HT.
  assert (H : ∀ U : tables,
             reached_with C is_local F U ->
             (∀ b : atom,
                holds (solution_of_tables U) b = true ->
                holds (solution_of_tables T) b = true) ->
             ∀ a : atom, holds (solution_of_tables U) a = true -> Pr a).
  { induction 1 as [ | first second U U' HU IH Hn]; intros Hincl a Ha.
    - rewrite holds_empty in Ha. discriminate.
    - assert (HincU : ∀ b : atom,
                 holds (solution_of_tables U) b = true ->
                 holds (solution_of_tables T) b = true).
      { intros b Hb. apply Hincl.
        exact (next_stage_with_incl _ _ _ _ _ _ _ _ Hn Hb). }
      apply (proj1 (Hn a)) in Ha as [Ha | Ha].
      + exact (IH HincU a Ha).
      + exact (Hstep first second U a HU HincU (IH HincU) Ha). }
  intros a Ha. exact (H T HT (fun b Hb => Hb) a Ha).
Qed.

(* ======================================================================== *)
(* The stages of the schedule                                               *)
(* ======================================================================== *)

Lemma concludes_ok : rules_ok concludes.
Proof.
  split; [ exact (fun _ _ _ _ _ _ H => H) | ].
  intros is_local G first second S a H. left. exact H.
Qed.

Lemma reached_with_of (is_local : field -> bool) (F : facts) (U : tables) :
  reached is_local F U -> reached_with concludes is_local F U.
Proof.
  induction 1 as [ | first second U U' _ IH Hn ]; [ constructor | ].
  exact (reached_with_next _ _ _ first second U U' IH Hn).
Qed.

Lemma reached_of_with (is_local : field -> bool) (F : facts) (U : tables) :
  reached_with concludes is_local F U -> reached is_local F U.
Proof.
  induction 1 as [ | first second U U' _ IH Hn ]; [ constructor | ].
  exact (reached_next _ _ first second U U' IH Hn).
Qed.

Lemma next_stage_incl (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) (a : atom) :
  next_stage is_local F first second U U' ->
  holds (solution_of_tables U) a = true ->
  holds (solution_of_tables U') a = true.
Proof.
  exact (next_stage_with_incl concludes is_local F first second U U' a).
Qed.

Lemma next_stage_concludes (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) (a : atom) :
  next_stage is_local F first second U U' ->
  concludes is_local (graph_of_facts F) first second
    (solution_of_tables U) a ->
  holds (solution_of_tables U') a = true.
Proof.
  exact (next_stage_with_concludes concludes is_local F first second U U' a).
Qed.

(* Each tuple of a stage is concluded at a stage before, within it. *)
Lemma reached_support (is_local : field -> bool) (F : facts) (U : tables) :
  reached is_local F U ->
  ∀ a : atom,
    holds (solution_of_tables U) a = true ->
    ∃ (first second : bool) (V : tables),
      reached is_local F V
      ∧ (∀ b : atom,
           holds (solution_of_tables V) b = true ->
           holds (solution_of_tables U) b = true)
      ∧ concludes is_local (graph_of_facts F) first second
          (solution_of_tables V) a.
Proof.
  intros HU a Ha.
  destruct (reached_with_support concludes is_local F U
              (reached_with_of _ _ _ HU) a Ha)
    as (f & s & V & HV & Hincl & Hc).
  exists f, s, V. exact (conj (reached_of_with _ _ _ HV) (conj Hincl Hc)).
Qed.

(* A local field is read only off a node with any source, by a read of
   a local field. *)
Lemma reached_reading_field (is_local : field -> bool) (F : facts)
    (U : tables) (relation : field) (x : node) :
  reached is_local F U ->
  mem_field_node relation x (t_reading_field U) = true ->
  ∃ base : node, (x, relation, base) ∈ f_accessor F
                 ∧ is_local relation = true.
Proof.
  intros HU.
  exact (reached_with_reading_field concludes concludes_ok is_local F U
           relation x (reached_with_of _ _ _ HU)).
Qed.

(* An induction on the stages that end within [T]. *)
Lemma stage_ind (is_local : field -> bool) (F : facts) (T : tables)
    (Pr : atom -> Prop) :
  (∀ (first second : bool) (U : tables) (a : atom),
     reached is_local F U ->
     (∀ b : atom,
        holds (solution_of_tables U) b = true ->
        holds (solution_of_tables T) b = true) ->
     (∀ b : atom, holds (solution_of_tables U) b = true -> Pr b) ->
     concludes is_local (graph_of_facts F) first second
       (solution_of_tables U) a ->
     Pr a) ->
  reached is_local F T ->
  ∀ a : atom, holds (solution_of_tables T) a = true -> Pr a.
Proof.
  intros Hstep HT.
  apply (stage_with_ind concludes is_local F T Pr);
    [ | exact (reached_with_of _ _ _ HT) ].
  intros first second U a HU.
  exact (Hstep first second U a (reached_of_with _ _ _ HU)).
Qed.

(* ======================================================================== *)
(* The tables of [inflate]                                                  *)
(* ======================================================================== *)

Lemma add_new_old {A : Type} (eqb : A -> A -> bool) (old new : list A)
    (x : A) :
  x ∈ old -> x ∈ add_new eqb old new.
Proof.
  unfold add_new. revert old.
  induction new as [ | y new IH]; intros old Hin; cbn [List.fold_left];
    [ exact Hin | ].
  apply IH. destruct (existsb (eqb y) old); [ exact Hin | right; exact Hin ].
Qed.

Lemma add_new_new {A : Type} (eqb : A -> A -> bool) (old new : list A)
    (x : A) :
  (∀ y z : A, eqb y z = true -> y = z) ->
  x ∈ new -> x ∈ add_new eqb old new.
Proof.
  intros Heqb. unfold add_new. revert old.
  induction new as [ | y new IH]; intros old Hin; [ destruct Hin | ].
  cbn [List.fold_left]. destruct Hin as [-> | Hin]; [ | exact (IH _ Hin) ].
  match goal with
  | |- x ∈ List.fold_left _ new ?acc =>
      assert (Hacc : x ∈ acc); [ | exact (add_new_old eqb acc new x Hacc) ]
  end.
  destruct (existsb (eqb x) old) eqn:E; [ | left; reflexivity ].
  apply existsb_exists in E as (z & Hz & Hxz).
  rewrite (Heqb x z Hxz). exact Hz.
Qed.

Lemma pair_eqb_eq (p q : node * node) : pair_eqb p q = true -> p = q.
Proof.
  destruct p as [a b], q as [c d]. unfold pair_eqb. cbn [fst snd].
  intros H. apply andb_true_iff in H as [H1 H2].
  apply P.node_eqb_eq in H1, H2. subst. reflexivity.
Qed.

Lemma field_node_eqb_eq (p q : field * node) :
  field_node_eqb p q = true -> p = q.
Proof.
  destruct p as [a b], q as [c d]. unfold field_node_eqb. cbn [fst snd].
  intros H. apply andb_true_iff in H as [H1 H2].
  apply P.field_eqb_eq in H1. apply P.node_eqb_eq in H2. subst.
  reflexivity.
Qed.

Lemma node_field_eqb_eq (p q : node * field) :
  node_field_eqb p q = true -> p = q.
Proof.
  destruct p as [a b], q as [c d]. unfold node_field_eqb. cbn [fst snd].
  intros H. apply andb_true_iff in H as [H1 H2].
  apply P.node_eqb_eq in H1. apply P.field_eqb_eq in H2. subst.
  reflexivity.
Qed.

(* The membership of a list built by [new_alias] and its kind, broken
   into the case of each rule. *)
Ltac break_in H :=
  repeat match type of H with
  | _ ∈ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | _ ∈ flat_map _ _ =>
      let t := fresh "t" in let Ht := fresh "Hin" in
      apply in_flat_map in H; destruct H as (t & Ht & H);
      repeat match goal with p : (_ * _)%type |- _ => destruct p end;
      cbn beta iota in H
  | _ ∈ when ?b _ =>
      let E := fresh "E" in
      destruct b eqn:E; [ cbn [when] in H | destruct H ]
  | _ ∈ [_] => destruct H as [H | []]
  | _ ∈ [] => destruct H
  end.

Ltac clean_tests :=
  repeat match goal with
  | H : (_, _) = (_, _) |- _ => injection H as <- <-
  | H : (_, _, _) = (_, _, _) |- _ => injection H as <- <- <-
  | H : _ && _ = true |- _ => apply andb_true_iff in H as [? ?]
  | H : negb _ = true |- _ => apply negb_true_iff in H
  | H : node_eqb _ _ = true |- _ => apply P.node_eqb_eq in H; subst
  | H : field_eqb _ _ = true |- _ => apply P.field_eqb_eq in H; subst
  | H : Nat.eqb _ _ = true |- _ => apply Nat.eqb_eq in H; subst
  | H : ?a = ?b |- _ => is_var a; is_var b; subst a
  end.

(* A premise of a rule: a fact of the graph, a tuple of the stage, or a
   test that held. *)
Ltac solve_cn_premise :=
  unfold_rels;
  first
    [ reflexivity
    | eassumption
    | apply P.mem_pair_In; eassumption
    | apply P.mem_field_node_In; eassumption
    | apply P.mem_node_In; eassumption
    | apply P.mem_node_field_In; eassumption ].

Ltac conclude_with :=
  first
    [ eapply cn_alias_input; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_propagate; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_if_any_source; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_constructor_usage; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_local_constructor_usage;
      solve [ repeat solve_cn_premise ]
    | eapply cn_alias_parameter_usage; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_accessor_source; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_local_accessor_source;
      solve [ repeat solve_cn_premise ]
    | eapply cn_alias_escaping_reading; solve [ repeat solve_cn_premise ]
    | eapply cn_alias_argument_source; solve [ repeat solve_cn_premise ]
    | eapply cn_has_usage_any; solve [ repeat solve_cn_premise ]
    | eapply cn_has_usage_alias; solve [ repeat solve_cn_premise ]
    | eapply cn_has_usage_accessor; solve [ repeat solve_cn_premise ]
    | eapply cn_has_usage_argument; solve [ repeat solve_cn_premise ]
    | eapply cn_has_source_any; solve [ repeat solve_cn_premise ]
    | eapply cn_has_source_alias; solve [ repeat solve_cn_premise ]
    | eapply cn_has_source_constructor; solve [ repeat solve_cn_premise ]
    | eapply cn_has_source_function_slot; solve [ repeat solve_cn_premise ]
    | eapply cn_has_source_parameter; solve [ repeat solve_cn_premise ]
    | eapply cn_any_usage_use; solve [ repeat solve_cn_premise ]
    | eapply cn_any_usage_alias; solve [ repeat solve_cn_premise ]
    | eapply cn_any_usage_constructor; solve [ repeat solve_cn_premise ]
    | eapply cn_any_usage_argument; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_input; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_zero_alloc; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_if_used; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_alias; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_parameter; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_accessor; solve [ repeat solve_cn_premise ]
    | eapply cn_any_source_use; solve [ repeat solve_cn_premise ]
    | eapply cn_any_usage_input; solve [ repeat solve_cn_premise ]
    | eapply cn_usages_accessor; solve [ repeat solve_cn_premise ]
    | eapply cn_usages_argument; solve [ repeat solve_cn_premise ]
    | eapply cn_usages_alias; solve [ repeat solve_cn_premise ]
    | eapply cn_sources_constructor; solve [ repeat solve_cn_premise ]
    | eapply cn_sources_parameter; solve [ repeat solve_cn_premise ]
    | eapply cn_sources_alias; solve [ repeat solve_cn_premise ]
    | eapply cn_escaping_field_rule; solve [ repeat solve_cn_premise ]
    | eapply cn_reading_field_rule; solve [ repeat solve_cn_premise ]
    | eapply cn_field_used_any_usage; solve [ repeat solve_cn_premise ]
    | eapply cn_field_used_usage; solve [ repeat solve_cn_premise ]
    | eapply cn_field_used_reading; solve [ repeat solve_cn_premise ]
    | eapply cn_field_used_local_source;
      solve [ repeat solve_cn_premise ] ].

(* A step of [inflate] adds only conclusions of the rules of both
   priorities on the tuples so far, the guards read off them. *)
Lemma step_sound (is_local : field -> bool) (F : facts) (U : tables)
    (a : atom) :
  holds (solution_of_tables (step is_local F U U)) a = true ->
  holds (solution_of_tables U) a = true
  ∨ concludes is_local (graph_of_facts F) true true (solution_of_tables U)
      a.
Proof.
  intros Ha.
  destruct a; cbn [holds solution_of_tables s_alias s_any_usage s_any_source
    s_has_usage s_has_source s_usages s_sources s_reading_field
    s_escaping_field s_field_used step t_alias t_any_usage t_any_source
    t_has_usage t_has_source t_usages t_sources t_reading_field
    t_escaping_field t_field_used] in Ha;
  first
    [ apply P.mem_pair_In in Ha | apply P.mem_node_In in Ha
    | apply P.mem_field_node_In in Ha | apply P.mem_node_field_In in Ha ];
  apply L.add_new_in in Ha as [Ha | Ha];
  try solve [ left; unfold_rels;
              first
                [ apply P.mem_pair_In; exact Ha | apply P.mem_node_In; exact Ha
                | apply P.mem_field_node_In; exact Ha
                | apply P.mem_node_field_In; exact Ha ] ];
  right;
  [ unfold new_alias in Ha | unfold new_any_usage in Ha
  | unfold new_any_source in Ha | unfold new_has_usage in Ha
  | unfold new_has_source in Ha | unfold new_usages in Ha
  | unfold new_sources in Ha | unfold new_reading_field in Ha
  | unfold new_escaping_field in Ha | unfold new_field_used in Ha ];
  break_in Ha; clean_tests; conclude_with.
Qed.

(* A test that the context makes true. *)
Ltac bool_true :=
  repeat first
    [ rewrite P.node_eqb_refl | rewrite P.field_eqb_refl
    | rewrite Nat.eqb_refl ];
  repeat match goal with
  | H : ?t = true |- context [?t] => rewrite H
  | H : ?t = false |- context [?t] => rewrite H
  end;
  reflexivity.

(* The membership of a conclusion in the list of the rules that conclude
   it: the facts and tuples of the context are the premises. *)
Ltac in_search :=
  match goal with
  | |- _ ∈ (_ ++ _) =>
      apply in_or_app; first [ left; in_search | right; in_search ]
  | |- ?y ∈ flat_map ?f ?l =>
      match goal with
      | H : ?t ∈ l |- _ =>
          apply (proj2 (in_flat_map f l y)); exists t;
          split; [ exact H | cbn beta iota; in_search ]
      end
  | |- _ ∈ when ?b _ =>
      let E := fresh "E" in
      assert (E : b = true) by bool_true;
      rewrite E; cbn [when]; in_search
  | |- _ ∈ [_] => left; reflexivity
  | |- _ ∈ _ => assumption
  end.

(* A step of [inflate] adds every conclusion of the rules of both
   priorities on the tuples so far, the guards read off them. *)
Lemma step_complete (is_local : field -> bool) (F : facts) (U : tables)
    (a : atom) :
  concludes is_local (graph_of_facts F) true true (solution_of_tables U) a ->
  holds (solution_of_tables (step is_local F U U)) a = true.
Proof.
  intros Hc.
  destruct Hc; unfold_rels; add_mems;
  cbn [step t_alias t_any_usage t_any_source t_has_usage t_has_source
       t_usages t_sources t_reading_field t_escaping_field t_field_used];
  first
    [ apply P.mem_pair_In; apply add_new_new; [ exact pair_eqb_eq | ]
    | apply P.mem_node_In; apply add_new_new; [ exact P.node_eqb_eq | ]
    | apply P.mem_field_node_In; apply add_new_new;
      [ exact field_node_eqb_eq | ]
    | apply P.mem_node_field_In; apply add_new_new;
      [ exact node_field_eqb_eq | ] ];
  first
    [ unfold new_alias; in_search | unfold new_any_usage; in_search
    | unfold new_any_source; in_search | unfold new_has_usage; in_search
    | unfold new_has_source; in_search | unfold new_usages; in_search
    | unfold new_sources; in_search | unfold new_reading_field; in_search
    | unfold new_escaping_field; in_search
    | unfold new_field_used; in_search ].
Qed.

Lemma step_keeps (is_local : field -> bool) (F : facts) (U : tables)
    (a : atom) :
  holds (solution_of_tables U) a = true ->
  holds (solution_of_tables (step is_local F U U)) a = true.
Proof.
  intros Ha.
  destruct a; unfold_rels;
  cbn [step t_alias t_any_usage t_any_source t_has_usage t_has_source
       t_usages t_sources t_reading_field t_escaping_field t_field_used];
  first
    [ apply P.mem_pair_In; apply add_new_old; apply P.mem_pair_In
    | apply P.mem_node_In; apply add_new_old; apply P.mem_node_In
    | apply P.mem_field_node_In; apply add_new_old;
      apply P.mem_field_node_In
    | apply P.mem_node_field_In; apply add_new_old;
      apply P.mem_node_field_In ];
  exact Ha.
Qed.

Lemma next_stage_step (is_local : field -> bool) (F : facts) (U : tables) :
  next_stage is_local F true true U (step is_local F U U).
Proof.
  intros a. split.
  - apply step_sound.
  - intros [Ha | Ha]; [ exact (step_keeps _ _ _ _ Ha) | ].
    exact (step_complete _ _ _ _ Ha).
Qed.

Lemma inflate_reached (is_local : field -> bool) (F : facts) (fuel : nat)
    (T : tables) :
  reached is_local F T -> reached is_local F (inflate is_local F fuel T).
Proof.
  revert T. induction fuel as [ | fuel IH]; intros T HT; cbn [inflate];
    [ exact HT | ].
  destruct (Nat.eqb _ _); [ exact HT | ].
  apply IH. exact (reached_next _ _ true true T _ HT (next_stage_step _ _ T)).
Qed.

Theorem inflate_schedule : inflate_schedule_statement.
Proof.
  intros is_local F fuel Hclosed. split; [ | exact Hclosed ].
  apply inflate_reached. apply reached_empty.
Qed.

(* ======================================================================== *)
(* The run of the compiler's schedule                                       *)
(* ======================================================================== *)

(* The tests of the checks of [check_closed], read back: a pass over a
   list at each member, and the first true test of each [||]. *)
Ltac open_check :=
  repeat
    match goal with
    | |- forallb _ _ = true =>
        apply forallb_forall;
        let x := fresh "x" in let Hin := fresh "Hin" in
        intros x Hin;
        repeat match goal with p : (_ * _)%type |- _ => destruct p end;
        cbn beta iota
    | |- (?a || ?b) = true =>
        let E := fresh "E" in
        destruct a eqn:E; [ reflexivity | cbn [orb] ]
    end.

Ltac clean_false :=
  repeat match goal with
  | H : _ || _ = false |- _ => apply orb_false_iff in H as [? ?]
  | H : negb _ = false |- _ => apply negb_false_iff in H
  end;
  clean_tests.

(* The conclusion in the goal, as a tuple of [U] that one of the two
   hypotheses gives. *)
Ltac conclude_goal Hf Hs :=
  match goal with
  | |- mem_pair ?x ?y (t_alias ?U) = true =>
      change (holds (solution_of_tables U) (Atom_alias x y) = true)
  | |- mem_node ?x (t_any_usage ?U) = true =>
      change (holds (solution_of_tables U) (Atom_any_usage x) = true)
  | |- mem_node ?x (t_any_source ?U) = true =>
      change (holds (solution_of_tables U) (Atom_any_source x) = true)
  | |- mem_node ?x (t_has_usage ?U) = true =>
      change (holds (solution_of_tables U) (Atom_has_usage x) = true)
  | |- mem_node ?x (t_has_source ?U) = true =>
      change (holds (solution_of_tables U) (Atom_has_source x) = true)
  | |- mem_pair ?x ?y (t_usages ?U) = true =>
      change (holds (solution_of_tables U) (Atom_usages x y) = true)
  | |- mem_pair ?x ?y (t_sources ?U) = true =>
      change (holds (solution_of_tables U) (Atom_sources x y) = true)
  | |- mem_field_node ?f ?x (t_reading_field ?U) = true =>
      change (holds (solution_of_tables U) (Atom_reading_field f x) = true)
  | |- mem_field_node ?f ?x (t_escaping_field ?U) = true =>
      change (holds (solution_of_tables U) (Atom_escaping_field f x) = true)
  | |- mem_node_field ?x ?f (t_field_used ?U) = true =>
      change (holds (solution_of_tables U) (Atom_field_used x f) = true)
  end;
  first [ apply Hf; conclude_with | apply Hs; conclude_with ].

(* Tables to which a step of either priority adds nothing pass
   [check_closed]. *)
Lemma check_closed_of_fixpoints (is_local : field -> bool) (F : facts)
    (U : tables) :
  (∀ a : atom,
     concludes is_local (graph_of_facts F) true false (solution_of_tables U)
       a ->
     holds (solution_of_tables U) a = true) ->
  (∀ a : atom,
     concludes is_local (graph_of_facts F) false true (solution_of_tables U)
       a ->
     holds (solution_of_tables U) a = true) ->
  check_closed is_local F U = true.
Proof.
  intros Hf Hs.
  unfold check_closed, check_alias_rules, check_has_usage_rules,
    check_has_source_rules, check_any_usage_rules, check_any_source_rules,
    check_usages_rules, check_sources_rules, check_local_rules,
    check_post_processing_rules.
  repeat (apply andb_true_iff; split).
  all: unfold check_alias_input, check_alias_propagate,
    check_alias_if_any_source, check_alias_constructor_usage,
    check_alias_local_constructor_usage, check_alias_parameter_usage,
    check_alias_accessor_source, check_alias_local_accessor_source,
    check_alias_escaping_reading, check_alias_argument_source,
    check_has_usage_any, check_has_usage_alias, check_has_usage_accessor,
    check_has_usage_argument, check_has_source_any, check_has_source_alias,
    check_has_source_constructor, check_has_source_function_slot,
    check_has_source_parameter, check_any_usage_use, check_any_usage_alias,
    check_any_usage_constructor, check_any_usage_argument,
    check_any_usage_input, check_any_source_input,
    check_any_source_zero_alloc, check_any_source_if_used,
    check_any_source_alias, check_any_source_parameter,
    check_any_source_accessor, check_any_source_use, check_usages_accessor,
    check_usages_argument, check_usages_alias, check_sources_constructor,
    check_sources_parameter, check_sources_alias, check_escaping_field_rule,
    check_reading_field_rule, check_field_used_any_usage,
    check_field_used_usage, check_field_used_reading,
    check_field_used_local_source.
  all: open_check; clean_false; conclude_goal Hf Hs.
Qed.

Lemma saturation_reached (is_local : field -> bool) (F : facts)
    (first second : bool) (U U' : tables) :
  saturation is_local F first second U U' ->
  reached is_local F U -> reached is_local F U'.
Proof.
  induction 1 as [ U Hn | U U' U'' Hn _ IH ]; intros HU; [ exact HU | ].
  apply IH. exact (reached_next _ _ _ _ _ _ HU Hn).
Qed.

Theorem make_schedule_solution : make_schedule_solution_statement.
Proof.
  intros is_local F T Hrun.
  assert (H : ∀ U U', schedule_run is_local F U U' ->
                      reached is_local F U -> schedule_solution is_local F U').
  { induction 1 as [ U Hf Hs | U U1 U2 U' H1 H2 _ IH ]; intros HU.
    - split; [ exact HU | ].
      apply check_closed_of_fixpoints.
      + intros a Ha. exact (next_stage_concludes _ _ _ _ _ _ _ Hf Ha).
      + intros a Ha. exact (next_stage_concludes _ _ _ _ _ _ _ Hs Ha).
    - apply IH. apply (saturation_reached _ _ _ _ _ _ H2).
      exact (saturation_reached _ _ _ _ _ _ H1 HU). }
  exact (H _ _ Hrun (reached_empty is_local F)).
Qed.

(* Each conclusion of a stage is derived, the guards read off the tables
   with no tuple, from the tuples of the stage, derived so by induction. *)
Theorem schedule_derivable : schedule_derivable_statement.
Proof.
  intros is_local F T a HT.
  apply (stage_ind is_local F T
           (derivable is_local (graph_of_facts F)
              (solution_of_tables empty_tables)));
    [ | exact HT ].
  intros f s U b _ _ IH Hcn.
  destruct Hcn;
  [> eapply by_alias_input
  | eapply by_alias_propagate
  | eapply by_alias_if_any_source
  | eapply by_alias_constructor_usage
  | eapply by_alias_local_constructor_usage
  | eapply by_alias_parameter_usage
  | eapply by_alias_accessor_source
  | eapply by_alias_local_accessor_source
  | eapply by_alias_escaping_reading
  | eapply by_alias_argument_source
  | eapply by_has_usage_any
  | eapply by_has_usage_alias
  | eapply by_has_usage_accessor
  | eapply by_has_usage_argument
  | eapply by_has_source_any
  | eapply by_has_source_alias
  | eapply by_has_source_constructor
  | eapply by_has_source_function_slot
  | eapply by_has_source_parameter
  | eapply by_any_usage_use
  | eapply by_any_usage_alias
  | eapply by_any_usage_constructor
  | eapply by_any_usage_argument
  | eapply by_any_source_input
  | eapply by_any_source_zero_alloc
  | eapply by_any_source_if_used
  | eapply by_any_source_alias
  | eapply by_any_source_parameter
  | eapply by_any_source_accessor
  | eapply by_any_source_use
  | eapply by_any_usage_input
  | eapply by_usages_accessor
  | eapply by_usages_argument
  | eapply by_usages_alias
  | eapply by_sources_constructor
  | eapply by_sources_parameter
  | eapply by_sources_alias
  | eapply by_escaping_field_rule
  | eapply by_reading_field_rule
  | eapply by_field_used_any_usage
  | eapply by_field_used_usage
  | eapply by_field_used_reading
  | eapply by_field_used_local_source ];
  solve
    [ repeat first
        [ eassumption | reflexivity
        | apply IH; cbn [holds]; eassumption ] ].
Qed.

(* ======================================================================== *)
(* [check_field_used_exact]                                                 *)
(* ======================================================================== *)

(* The tests in the goal that hypotheses answer, answered. *)
Ltac rewrite_bools :=
  repeat match goal with
  | H : ?t = true |- context [?t] => progress rewrite H
  | H : ?t = false |- context [?t] => progress rewrite H
  end.

(* An [existsb] in the goal, whose witnesses are among the hypotheses
   and whose tests they answer. *)
Ltac solve_existsb :=
  repeat first
    [ reflexivity
    | progress rewrite ?P.node_eqb_refl, ?P.field_eqb_refl, ?Nat.eqb_refl
    | progress rewrite_bools
    | progress cbn [andb orb negb]
    | apply andb_true_iff; split
    | apply existsb_exists; eexists; split; [ eassumption | cbn beta iota ]
    ].

(* The tuples of the stage [V], which the tables [T] hold, as tuples of
   [T]. *)
Ltac lift V Hincl :=
  repeat match goal with
  | H : mem_node ?x (t_any_usage V) = true |- _ =>
      apply (Hincl (Atom_any_usage x)) in H
  | H : mem_node ?x (t_any_source V) = true |- _ =>
      apply (Hincl (Atom_any_source x)) in H
  | H : mem_node ?x (t_has_usage V) = true |- _ =>
      apply (Hincl (Atom_has_usage x)) in H
  | H : mem_node ?x (t_has_source V) = true |- _ =>
      apply (Hincl (Atom_has_source x)) in H
  | H : mem_pair ?x ?y (t_alias V) = true |- _ =>
      apply (Hincl (Atom_alias x y)) in H
  | H : mem_pair ?x ?y (t_usages V) = true |- _ =>
      apply (Hincl (Atom_usages x y)) in H
  | H : mem_pair ?x ?y (t_sources V) = true |- _ =>
      apply (Hincl (Atom_sources x y)) in H
  | H : mem_field_node ?f ?x (t_reading_field V) = true |- _ =>
      apply (Hincl (Atom_reading_field f x)) in H
  | H : mem_field_node ?f ?x (t_escaping_field V) = true |- _ =>
      apply (Hincl (Atom_escaping_field f x)) in H
  | H : mem_node_field ?x ?f (t_field_used V) = true |- _ =>
      apply (Hincl (Atom_field_used x f)) in H
  end;
  unfold_rels.

(* Each tuple of [field_of_constructor_is_used] is concluded at a stage
   by one of the four rules of the post-processing, from tuples that the
   tables keep: the test of that rule finds them. *)
Lemma field_used_exact_with (C : rules) (HC : rules_ok C)
    (is_local : field -> bool) (F : facts) (T : tables) :
  reached_with C is_local F T -> check_field_used_exact is_local F T = true.
Proof.
  intros Hreach.
  unfold check_field_used_exact. apply forallb_forall.
  intros [base relation] Hin.
  destruct (reached_with_support C is_local F T Hreach
              (Atom_field_used base relation)
              (proj2 (P.mem_node_field_In _ _ _) Hin))
    as (f & s & V & _ & Hincl & Hc).
  invert_rule HC Hc; subst; unfold_rels; lift V Hincl; add_mems;
    rewrite !orb_true_iff.
  - left; left; left. unfold derived_by_field_used_any_usage.
    solve_existsb.
  - left; left; right. unfold derived_by_field_used_usage.
    solve_existsb.
  - left; right. unfold derived_by_field_used_reading. solve_existsb.
  - right. unfold derived_by_field_used_local_source. solve_existsb.
Qed.

Theorem schedule_field_used_exact : schedule_field_used_exact_statement.
Proof.
  intros is_local F T [Hreach _].
  exact (field_used_exact_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach)).
Qed.

(* ======================================================================== *)
(* [check_apply_widgets]                                                    *)
(* ======================================================================== *)

Abbreviation known := (Field_call_witness Known_arity_code_pointer).

(* A premise of a rule, in the context. *)
Ltac prem := unfold_rels; first [ reflexivity | eassumption ].

Section Widgets.

Variable C : rules.
Hypothesis HC : rules_ok C.
Variable is_local : field -> bool.
Variable F : facts.
(* The node that the widgets are read off. *)
Variable n : node.
Hypothesis Hknown : is_local known = false.

(* [a] is read off [n] with the field of known arity, and gets a source
   from that read only or from aliases that hold where [n] has any
   source. *)
Definition widget_of (a : node) : Prop :=
  L.read_only F a known n true ∧ (a, known, n) ∈ f_accessor F.

(* What two widgets have of a stage, the one of the other. *)
Definition winv (U : tables) : Prop :=
  ∀ a a' : node,
    widget_of a -> widget_of a' ->
    (∀ from : node,
       mem_pair a from (t_alias U) = true ->
       mem_pair a' from (t_alias U) = true
       ∨ mem_node a' (t_any_source U) = true)
    ∧ (mem_node a (t_any_source U) = true ->
       mem_node a' (t_any_source U) = true)
    ∧ (∀ y : node,
         mem_pair a y (t_sources U) = true ->
         mem_pair a' y (t_sources U) = true).

(* A step concludes of a widget what it concludes of the other: the
   rules read the same tuples and the same guards. *)
Lemma winv_reached_with (U : tables) :
  reached_with C is_local F U -> winv U.
Proof.
  induction 1 as [ | first second U U' HU IH Hn].
  - intros a a' _ _. cbn.
    split; [ | split ]; intros; discriminate.
  - intros a a' [Ra Aa] [Ra' Aa'].
    destruct (IH a a' (conj Ra Aa) (conj Ra' Aa')) as (IA & IB & ID).
    destruct (IH a' a (conj Ra' Aa') (conj Ra Aa)) as (_ & IB' & _).
    pose proof (fun b => next_stage_with_incl _ _ _ _ _ _ _ b Hn) as Hup.
    pose proof (fun b => next_stage_with_concludes _ _ _ _ _ _ _ b Hn) as Hcn.
    cbv beta in Hup, Hcn.
    (* an alias of [a] is one of [a'], or [a'] has any source *)
    assert (HA : ∀ from : node,
               mem_pair a from (t_alias U') = true ->
               mem_pair a' from (t_alias U') = true
               ∨ mem_node a' (t_any_source U') = true).
    { intros from Hal.
      apply (proj1 (Hn (Atom_alias a from))) in Hal as [Hal | Hc].
      - destruct (IA from Hal) as [H | H];
          [ left; exact (Hup (Atom_alias a' from) H)
          | right; exact (Hup (Atom_any_source a') H) ].
      - invert_rule HC Hc; subst; unfold_rels.
        + exfalso. eapply (L.ro_alias _ _ _ _ _ Ra). eassumption.
        + exfalso. eapply (L.ro_propagate _ _ _ _ _ Ra). eassumption.
        + match goal with
          | H : (_, a, _) ∈ f_alias_if_any_source F |- _ =>
              destruct (L.ro_if_any_source _ _ _ _ _ Ra _ _ H) as [_ ->]
          end.
          right. apply (Hcn (Atom_any_source a')).
          apply (rules_of _ HC); eapply cn_any_source_accessor; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (L.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          left. apply (Hcn (Atom_alias a' from)).
          apply (rules_of _ HC); eapply cn_alias_constructor_usage; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (L.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          congruence.
        + exfalso. eapply (L.ro_parameter_to _ _ _ _ _ Ra). eassumption.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (L.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          left. apply (Hcn (Atom_alias a' from)).
          apply (rules_of _ HC); eapply cn_alias_accessor_source; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (L.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          congruence.
        + match goal with
          | H : mem_field_node ?r a (t_reading_field U) = true |- _ =>
              destruct (reached_with_reading_field _ HC _ _ _ _ _ HU H)
                as (b & Hb & Hl)
          end.
          destruct (L.ro_accessor _ _ _ _ _ Ra _ _ Hb) as [-> ->].
          congruence.
        + exfalso. eapply (L.ro_parameter_to _ _ _ _ _ Ra). eassumption. }
    (* any source *)
    assert (HB : mem_node a (t_any_source U') = true ->
                 mem_node a' (t_any_source U') = true).
    { intros Has.
      apply (proj1 (Hn (Atom_any_source a))) in Has as [Has | Hc];
        [ exact (Hup (Atom_any_source a') (IB Has)) | ].
      invert_rule HC Hc; subst; unfold_rels.
      - exfalso. eapply (L.ro_any_source _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (L.ro_zero_alloc _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (L.ro_if_used _ _ _ _ _ Ra). eassumption.
      - match goal with
        | H : mem_pair a ?from (t_alias U) = true,
          H' : mem_node ?from (t_any_source U) = true |- _ =>
            destruct (IA from H) as [Hal' | Has'];
            [ apply (Hcn (Atom_any_source a'));
              apply (rules_of _ HC); eapply cn_any_source_alias; prem
            | exact (Hup (Atom_any_source a') Has') ]
        end.
      - exfalso. eapply (L.ro_parameter_to _ _ _ _ _ Ra). eassumption.
      - match goal with
        | H : (a, _, _) ∈ f_accessor F |- _ =>
            destruct (L.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
        end.
        apply (Hcn (Atom_any_source a')).
        apply (rules_of _ HC); eapply cn_any_source_accessor; prem.
      - exfalso. eapply (L.ro_use _ _ _ _ _ Ra). eassumption. }
    (* sources *)
    assert (HD : ∀ y : node,
               mem_pair a y (t_sources U') = true ->
               mem_pair a' y (t_sources U') = true).
    { intros y Hs.
      apply (proj1 (Hn (Atom_sources a y))) in Hs as [Hs | Hc];
        [ exact (Hup (Atom_sources a' y) (ID y Hs)) | ].
      invert_rule HC Hc; subst; unfold_rels.
      - exfalso. eapply (L.ro_constructor _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (L.ro_parameter_base _ _ _ _ _ Ra). eassumption.
      - assert (Hna' : mem_node a' (t_any_source U) = false).
        { apply Bool.not_true_iff_false. intros Hx. apply IB' in Hx.
          congruence. }
        match goal with
        | H : mem_pair a ?from (t_alias U) = true |- _ =>
            destruct (IA from H) as [Hal' | Has'];
            [ | rewrite Has' in Hna'; discriminate Hna' ]
        end.
        apply (Hcn (Atom_sources a' y)).
        apply (rules_of _ HC); eapply cn_sources_alias; prem. }
    split; [ exact HA | split; [ exact HB | exact HD ] ].
Qed.

End Widgets.

(* Two nodes read off one node with the field of known arity, each only
   read into, have the same [any_source] and the same [sources], at each
   stage. *)
Lemma apply_widgets_with (C : rules) (HC : rules_ok C)
    (is_local : field -> bool) (F : facts) (T : tables) :
  is_local_slots_only is_local -> reached_with C is_local F T ->
  check_widgets_read_only F = true -> check_apply_widgets F T = true.
Proof.
  intros Hslots Hreach Hcheck.
  assert (Hknown : is_local known = false).
  { destruct (is_local known) eqn:E; [ | reflexivity ].
    destruct (Hslots _ E) as [[w Hw] | [fs Hfs]]; discriminate. }
  unfold check_widgets_read_only in Hcheck.
  rewrite forallb_forall in Hcheck.
  unfold check_apply_widgets. apply forallb_forall.
  intros [[a f] n] Hacc. apply forallb_forall.
  intros [[a' f'] n'] Hacc'. cbn beta iota.
  destruct (field_eqb f known && field_eqb f' f && node_eqb n' n) eqn:E;
    [ | reflexivity ].
  apply andb_true_iff in E as [E Hn]. apply andb_true_iff in E as [Hf Hf'].
  apply P.field_eqb_eq in Hf, Hf'. apply P.node_eqb_eq in Hn. subst.
  pose proof (Hcheck _ Hacc) as Hro. pose proof (Hcheck _ Hacc') as Hro'.
  cbn beta iota in Hro, Hro'. rewrite P.field_eqb_refl in Hro, Hro'.
  cbn in Hro, Hro'.
  apply L.only_read_into_read_only in Hro, Hro'.
  destruct (winv_reached_with C HC is_local F n Hknown T Hreach a a'
              (conj Hro Hacc)
              (conj Hro' Hacc'))
    as (_ & HB & HD).
  destruct (winv_reached_with C HC is_local F n Hknown T Hreach a' a
              (conj Hro' Hacc')
              (conj Hro Hacc))
    as (_ & HB' & _).
  cbn [negb orb]. apply andb_true_iff. split.
  - apply Bool.eqb_true_iff. apply Bool.eq_iff_eq_true.
    split; [ exact HB | exact HB' ].
  - apply forallb_forall. intros [x y] Hin. cbn beta iota.
    destruct (node_eqb x a) eqn:Ex; [ | reflexivity ].
    apply P.node_eqb_eq in Ex. subst x. cbn.
    exact (HD y (proj2 (P.mem_pair_In _ _ _) Hin)).
Qed.

(* Two nodes read off one node with the field of known arity, each only
   read into, have the same [any_source] and the same [sources], at each
   stage. *)
Lemma winv_reached (is_local : field -> bool) (F : facts) (n : node) :
  is_local known = false ->
  ∀ U : tables, reached is_local F U -> winv F n U.
Proof.
  intros Hknown U HU.
  exact (winv_reached_with concludes concludes_ok is_local F n Hknown U
           (reached_with_of _ _ _ HU)).
Qed.

Theorem schedule_apply_widgets : schedule_apply_widgets_statement.
Proof.
  intros is_local F T Hslots [Hreach _] Hcheck.
  exact (apply_widgets_with concludes concludes_ok is_local F T Hslots
           (reached_with_of _ _ _ Hreach) Hcheck).
Qed.

(* ======================================================================== *)
(* [check_unboxed_reads]                                                    *)
(* ======================================================================== *)

Section Flow.

Variable C : rules.
Hypothesis HC : rules_ok C.
Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hreach : reached_with C is_local F T.
Hypothesis Hclosed : check_closed is_local F T = true.

(* A node with a source has any source, or a source that has a source:
   each rule that gives a node a source gives it one of its own, or
   carries one along an alias, or gives it any source. *)
Lemma sched_has_source_allocation_with (x : node) :
  mem_node x (t_has_source T) = true ->
  mem_node x (t_any_source T) = true
  ∨ ∃ s : node,
      mem_pair x s (t_sources T) = true ∧ mem_node s (t_has_source T) = true.
Proof.
  pose proof (P.check_closed_sound is_local F T Hclosed) as Hc.
  set (Pr := fun a : atom =>
         match a with
         | Atom_has_source n =>
           mem_node n (t_any_source T) = true
           ∨ ∃ s : node,
               mem_pair n s (t_sources T) = true
               ∧ mem_node s (t_has_source T) = true
         | _ => True
         end).
  intros Hx. change (Pr (Atom_has_source x)).
  apply (stage_with_ind C is_local F T Pr); [ | exact Hreach | exact Hx ].
  intros f s U a HU Hincl IH Hcn.
  destruct_rule HC Hcn; cbn [Pr]; trivial; unfold_rels.
  - left. exact (Hincl (Atom_any_source x0) H0).
  - (* along an alias *)
    pose proof (IH (Atom_has_source from) H0) as IHf. cbn [Pr] in IHf.
    pose proof (Hincl (Atom_alias to_ from) H1) as Hal. unfold_rels.
    destruct (mem_node from (t_any_source T)) eqn:Ef.
    { left. exact (any_source_alias _ _ _ Hc from to_ Hal Ef). }
    destruct (mem_node to_ (t_any_source T)) eqn:Et; [ left; reflexivity | ].
    destruct IHf as [Hany | (s0 & Hs & Hhs)]; [ congruence | ].
    right. exists s0. split; [ | exact Hhs ].
    exact (sources_alias _ _ _ Hc from to_ s0 Hs Ef Hal Et).
  - (* a constructor: its own source *)
    pose proof (Hincl (Atom_has_source from) H0) as Hf. unfold_rels.
    destruct (mem_node base (t_any_source T)) eqn:Eb; [ left; reflexivity | ].
    right. exists base. split.
    + exact (sources_constructor _ _ _ Hc from relation base H1 Eb).
    + exact (has_source_constructor _ _ _ Hc from relation base Hf H1).
  - destruct (mem_node base (t_any_source T)) eqn:Eb; [ left; reflexivity | ].
    right. exists base. split.
    + exact (sources_constructor _ _ _ Hc from relation base H0 Eb).
    + exact (has_source_function_slot _ _ _ Hc from relation base H0 H1).
  - pose proof (Hincl (Atom_has_usage to_) H0) as Ht. unfold_rels.
    destruct (mem_node base (t_any_source T)) eqn:Eb; [ left; reflexivity | ].
    right. exists base. split.
    + exact (sources_parameter _ _ _ Hc to_ relation base H1 Eb).
    + exact (has_source_parameter _ _ _ Hc to_ relation base Ht H1).
Qed.

(* [any_usage] goes back along the aliases that carry a source. *)
Lemma sched_sources_any_usage_with (y s : node) :
  mem_pair y s (t_sources T) = true ->
  mem_node y (t_any_usage T) = true -> mem_node s (t_any_usage T) = true.
Proof.
  pose proof (P.check_closed_sound is_local F T Hclosed) as Hc.
  set (Pr := fun a : atom =>
         match a with
         | Atom_sources y s =>
           mem_node y (t_any_usage T) = true ->
           mem_node s (t_any_usage T) = true
         | _ => True
         end).
  intros Hys. change (Pr (Atom_sources y s)).
  apply (stage_with_ind C is_local F T Pr); [ | exact Hreach | exact Hys ].
  intros f s0 U a HU Hincl IH Hcn.
  destruct_rule HC Hcn; cbn [Pr]; trivial; unfold_rels.
  intros Hto. apply (IH (Atom_sources from source) H0).
  pose proof (Hincl (Atom_alias to_ from) H2) as Hal. unfold_rels.
  exact (any_usage_alias _ _ _ Hc to_ from Hto Hal).
Qed.

(* What [usages b u] says: [u] is reached from [b] along aliases, so
   that it has any source if [b] has, and the sources of [b] otherwise. *)
Lemma sched_usages_flow_with (b u : node) :
  mem_pair b u (t_usages T) = true ->
  (mem_node b (t_any_source T) = true -> mem_node u (t_any_source T) = true)
  ∧ ∀ s : node,
      mem_pair b s (t_sources T) = true ->
      mem_node u (t_any_source T) = true ∨ mem_pair u s (t_sources T) = true.
Proof.
  pose proof (P.check_closed_sound is_local F T Hclosed) as Hc.
  set (Pr := fun a : atom =>
         match a with
         | Atom_usages b u =>
           (mem_node b (t_any_source T) = true ->
            mem_node u (t_any_source T) = true)
           ∧ ∀ s : node,
               mem_pair b s (t_sources T) = true ->
               mem_node u (t_any_source T) = true
               ∨ mem_pair u s (t_sources T) = true
         | _ => True
         end).
  intros Hbu. change (Pr (Atom_usages b u)).
  apply (stage_with_ind C is_local F T Pr); [ | exact Hreach | exact Hbu ].
  intros f s0 U a HU Hincl IH Hcn.
  destruct_rule HC Hcn; cbn [Pr]; trivial; unfold_rels.
  - split; [ exact (fun H => H) | intros s Hs; right; exact Hs ].
  - split; [ exact (fun H => H) | intros s Hs; right; exact Hs ].
  - destruct (IH (Atom_usages to_ usage) H0) as [IHany IHsrc].
    pose proof (Hincl (Atom_alias to_ from) H2) as Hal. unfold_rels.
    assert (Hany : mem_node from (t_any_source T) = true ->
                   mem_node usage (t_any_source T) = true).
    { intros Hf. apply IHany.
      exact (any_source_alias _ _ _ Hc from to_ Hal Hf). }
    split; [ exact Hany | ].
    intros s Hs.
    destruct (mem_node from (t_any_source T)) eqn:Ef;
      [ left; exact (Hany eq_refl) | ].
    destruct (mem_node to_ (t_any_source T)) eqn:Et;
      [ left; exact (IHany eq_refl) | ].
    apply IHsrc. exact (sources_alias _ _ _ Hc from to_ s Hs Ef Hal Et).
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
Lemma sched_alias_into_with (from : node) :
  mem_pair x from (t_alias T) = true ->
  (∃ b : node,
     (b, f, from) ∈ f_constructor F ∧ mem_pair b y (t_usages T) = true)
  ∨ (∃ bs : node,
       mem_pair y bs (t_sources T) = true ∧ (bs, f, from) ∈ f_constructor F).
Proof.
  intros Hal.
  destruct (reached_with_support C is_local F T Hreach (Atom_alias x from) Hal)
    as (fs & ss & V & HV & Hincl & Hcn).
  invert_rule HC Hcn; subst; unfold_rels.
  - exfalso. eapply (L.ro_alias _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L.ro_propagate _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : (_, x, _) ∈ f_alias_if_any_source F |- _ =>
        destruct (L.ro_if_any_source _ _ _ _ _ Hro _ _ H) as [Habs _]
    end.
    discriminate Habs.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    left. eexists. split; [ eassumption | ].
    match goal with
    | H : mem_pair ?b y (t_usages V) = true |- _ =>
        exact (Hincl (Atom_usages b y) H)
    end.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    congruence.
  - exfalso. eapply (L.ro_parameter_to _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    right. eexists. split; [ | eassumption ].
    match goal with
    | H : mem_pair y ?bs (t_sources V) = true |- _ =>
        exact (Hincl (Atom_sources y bs) H)
    end.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    congruence.
  - match goal with
    | H : mem_field_node ?r x (t_reading_field V) = true |- _ =>
        destruct (reached_with_reading_field _ HC _ _ _ _ _ HV H)
          as (b & Hb & Hl)
    end.
    destruct (L.ro_accessor _ _ _ _ _ Hro _ _ Hb) as [-> ->].
    congruence.
  - exfalso. eapply (L.ro_parameter_to _ _ _ _ _ Hro). eassumption.
Qed.

(* [x] has any source through an alias, or as [y] has. *)
Lemma sched_any_source_into_with :
  mem_node x (t_any_source T) = true ->
  (∃ from : node,
     mem_pair x from (t_alias T) = true
     ∧ mem_node from (t_any_source T) = true)
  ∨ mem_node y (t_any_source T) = true.
Proof.
  intros Has.
  destruct (reached_with_support C is_local F T Hreach (Atom_any_source x) Has)
    as (fs & ss & V & HV & Hincl & Hcn).
  invert_rule HC Hcn; subst; unfold_rels.
  - exfalso. eapply (L.ro_any_source _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L.ro_zero_alloc _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L.ro_if_used _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : mem_pair x ?from (t_alias V) = true,
      H' : mem_node ?from (t_any_source V) = true |- _ =>
        left; exists from;
        exact (conj (Hincl (Atom_alias x from) H)
                 (Hincl (Atom_any_source from) H'))
    end.
  - exfalso. eapply (L.ro_parameter_to _ _ _ _ _ Hro). eassumption.
  - match goal with
    | H : (x, _, _) ∈ f_accessor F |- _ =>
        destruct (L.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
    end.
    right.
    match goal with
    | H : mem_node y (t_any_source V) = true |- _ =>
        exact (Hincl (Atom_any_source y) H)
    end.
  - exfalso. eapply (L.ro_use _ _ _ _ _ Hro). eassumption.
Qed.

(* [x] has a source if it has any, or through an alias. *)
Lemma sched_has_source_into_with :
  mem_node x (t_has_source T) = true ->
  mem_node x (t_any_source T) = true
  ∨ ∃ from : node,
      mem_pair x from (t_alias T) = true
      ∧ mem_node from (t_has_source T) = true.
Proof.
  intros Hhs.
  destruct (reached_with_support C is_local F T Hreach (Atom_has_source x) Hhs)
    as (fs & ss & V & HV & Hincl & Hcn).
  invert_rule HC Hcn; subst; unfold_rels.
  - left.
    match goal with
    | H : mem_node x (t_any_source V) = true |- _ =>
        exact (Hincl (Atom_any_source x) H)
    end.
  - match goal with
    | H : mem_pair x ?from (t_alias V) = true,
      H' : mem_node ?from (t_has_source V) = true |- _ =>
        right; exists from;
        exact (conj (Hincl (Atom_alias x from) H)
                 (Hincl (Atom_has_source from) H'))
    end.
  - exfalso. eapply (L.ro_constructor _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L.ro_constructor _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (L.ro_parameter_base _ _ _ _ _ Hro). eassumption.
Qed.

End Read_only.

End Flow.

Section Flow_schedule.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hreach : reached is_local F T.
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
  exact (sched_has_source_allocation_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach) Hclosed x).
Qed.

(* [any_usage] goes back along the aliases that carry a source. *)
Lemma sched_sources_any_usage (y s : node) :
  mem_pair y s (t_sources T) = true ->
  mem_node y (t_any_usage T) = true -> mem_node s (t_any_usage T) = true.
Proof.
  exact (sched_sources_any_usage_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach) Hclosed y s).
Qed.

(* What [usages b u] says: [u] is reached from [b] along aliases, so
   that it has any source if [b] has, and the sources of [b] otherwise. *)
Lemma sched_usages_flow (b u : node) :
  mem_pair b u (t_usages T) = true ->
  (mem_node b (t_any_source T) = true -> mem_node u (t_any_source T) = true)
  ∧ ∀ s : node,
      mem_pair b s (t_sources T) = true ->
      mem_node u (t_any_source T) = true ∨ mem_pair u s (t_sources T) = true.
Proof.
  exact (sched_usages_flow_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach) Hclosed b u).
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
  exact (sched_alias_into_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach) x f y Hro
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
  exact (sched_any_source_into_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach) x f y Hro).
Qed.

(* [x] has a source if it has any, or through an alias. *)
Lemma sched_has_source_into :
  mem_node x (t_has_source T) = true ->
  mem_node x (t_any_source T) = true
  ∨ ∃ from : node,
      mem_pair x from (t_alias T) = true
      ∧ mem_node from (t_has_source T) = true.
Proof.
  exact (sched_has_source_into_with concludes concludes_ok is_local F T
           (reached_with_of _ _ _ Hreach) x f y Hro).
Qed.

End Read_only.

End Flow_schedule.

(* A read [x] of a node [y] that the allocation [a] to unbox dominates:
   [y] has no [any_usage], as [a] would have it; and the source of [x]
   comes, through the one alias the read gives it, from a field [f] of
   an allocation that [y] may come from, which is [a], the one source of
   [y] that has a source. The proof of
   FlambdaReaperLeastProofs.least_unboxed_reads, with the rules that
   concluded each tuple at a stage of the schedule in place of its
   derivation. *)
Lemma unboxed_reads_with (C : rules) (HC : rules_ok C)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) :
  reached_with C is_local F T -> check_closed is_local F T = true ->
  check_reads_read_only is_local F (derive_dominated T)
    (derive_to_unbox is_local F T cannot_change max_unbox_size
       lambda_lifting)
  = true ->
  check_unboxed_reads F T (derive_dominated T)
    (derive_to_unbox is_local F T cannot_change max_unbox_size
       lambda_lifting)
  = true.
Proof.
  intros Hreach Hclosed Hcheck.
  pose proof (P.check_closed_sound is_local F T Hclosed) as Hc.
  set (to_unbox := derive_to_unbox is_local F T cannot_change
                     max_unbox_size lambda_lifting) in *.
  unfold check_reads_read_only in Hcheck. rewrite forallb_forall in Hcheck.
  unfold check_unboxed_reads. apply forallb_forall.
  intros [[x f] y] Hacc. cbn beta iota.
  destruct (mem_node x (t_has_source T) && mem_node x (t_has_usage T)
            && negb (has_to_be_unboxed (derive_dominated T) to_unbox x))
    eqn:Hx; [ | reflexivity ].
  apply andb_true_iff in Hx as [Hx _]. apply andb_true_iff in Hx as [Hhs _].
  cbn [negb orb]. apply forallb_forall. intros [a y'] Hd. cbn beta iota.
  destruct (node_eqb y y' && mem_node a to_unbox) eqn:Ha;
    [ | reflexivity ].
  apply andb_true_iff in Ha as [Hy Ha]. apply P.node_eqb_eq in Hy.
  subst y'.
  destruct (L.dominated_spec T a y Hd) as (Hya & Hha & Hnoany & Huniq).
  (* The read of [y] is only read into. *)
  assert (Hunboxed : has_to_be_unboxed (derive_dominated T) to_unbox y
                     = true).
  { unfold has_to_be_unboxed. apply existsb_exists. exists (a, y).
    split; [ exact Hd | ]. cbn beta iota. rewrite P.node_eqb_refl, Ha.
    reflexivity. }
  pose proof (Hcheck _ Hacc) as Hro. cbn beta iota in Hro.
  rewrite Hunboxed in Hro. cbn [negb orb] in Hro.
  apply andb_true_iff in Hro as [Hnl Hro]. apply negb_true_iff in Hnl.
  apply L.only_read_into_read_only in Hro.
  apply andb_true_iff. split.
  - (* [y] has a source [a] that would have [any_usage] *)
    apply negb_true_iff.
    destruct (mem_node y (t_any_usage T)) eqn:Hyu; [ | reflexivity ].
    exfalso.
    pose proof (sched_sources_any_usage_with C HC is_local F T Hreach
                  Hclosed y a
                  Hya Hyu) as Hau.
    rewrite (L.to_unbox_no_any_usage is_local F T cannot_change
               max_unbox_size lambda_lifting a Ha) in Hau.
    discriminate.
  - (* [x] has its source from the field [f] of [a] *)
    assert (Hal : ∃ from : node,
                    mem_pair x from (t_alias T) = true
                    ∧ mem_node from (t_has_source T) = true).
    { destruct (sched_has_source_into_with C HC is_local F T Hreach x f y
                  Hro Hhs)
        as [Hany | (from & Hal & Hfrom)].
      - destruct (sched_any_source_into_with C HC is_local F T Hreach x f y
                    Hro Hany)
          as [(from & Hal & Hfrom) | Hyany].
        + exists from. split; [ exact Hal | ].
          exact (has_source_any _ _ _ Hc from Hfrom).
        + congruence.
      - exists from. split; [ exact Hal | exact Hfrom ]. }
    destruct Hal as (from & Hal & Hfrom).
    assert (Hcons : (a, f, from) ∈ f_constructor F).
    { destruct (sched_alias_into_with C HC is_local F T Hreach x f y Hro Hnl
                  from Hal)
        as [(b & Hb & Hu) | (bs & Hs & Hb)].
      - (* [b] flows to [y]: a source of [y] with a source *)
        destruct (sched_usages_flow_with C HC is_local F T Hreach Hclosed b y
                    Hu)
          as [Hfa Hfs].
        assert (Hbs : mem_node b (t_any_source T) = false).
        { destruct (mem_node b (t_any_source T)) eqn:E; [ | reflexivity ].
          rewrite (Hfa eq_refl) in Hnoany. discriminate. }
        pose proof (sources_constructor _ _ _ Hc from f b Hb Hbs) as Hbb.
        unfold_rels.
        destruct (Hfs b Hbb) as [Hyany | Hyb]; [ congruence | ].
        rewrite (Huniq b Hyb
                   (has_source_constructor _ _ _ Hc from f b Hfrom Hb))
          in Hb.
        exact Hb.
      - (* [bs] is a source of [y] with a source *)
        rewrite (Huniq bs Hs
                   (has_source_constructor _ _ _ Hc from f bs Hfrom Hb))
          in Hb.
        exact Hb. }
    apply (L.single_field_source_found F T a from f Hcons).
    exact (sched_has_source_allocation_with C HC is_local F T Hreach Hclosed
             from
             Hfrom).
Qed.

Theorem schedule_unboxed_reads : schedule_unboxed_reads_statement.
Proof.
  intros is_local F T cannot_change max_unbox_size lambda_lifting
    [Hreach Hclosed] Hcheck.
  exact (unboxed_reads_with concludes concludes_ok is_local F T cannot_change
           max_unbox_size lambda_lifting (reached_with_of _ _ _ Hreach)
           Hclosed Hcheck).
Qed.

(* ======================================================================== *)
(* The statements of the rebuild for the tables of the schedule             *)
(* ======================================================================== *)

Theorem schedule_rebuild_refines_observably :
  schedule_rebuild_refines_observably_statement.
Proof.
  intros flag is_local u e T preserve_direct_calls Hslots Hlocal Hfrag
    Hstatic Hkinded Hwf Hexits Hsched.
  exact (FlambdaReaperRebuildProofs.rebuild_refines_observably flag is_local
           u e T preserve_direct_calls Hslots Hlocal Hfrag Hstatic Hkinded
           Hwf Hexits (proj2 Hsched)
           (schedule_field_used_exact _ _ _ Hsched)).
Qed.

Theorem schedule_rebuild_cc_refines_observably :
  schedule_rebuild_cc_refines_observably_statement.
Proof.
  intros flag is_local u e T preserve_direct_calls Hslots Hlocal Hfrag
    Hstatic Hkinded Hwf Hexits Hsched Hwidgets.
  exact (FlambdaReaperCallingConventionsProofs.rebuild_cc_refines_observably
           flag is_local u e T
           (derive_cannot_change (traverse_unit flag u e) T)
           preserve_direct_calls Hslots Hlocal Hfrag Hstatic Hkinded Hwf
           Hexits (proj2 Hsched) (schedule_field_used_exact _ _ _ Hsched)
           (proj1
              (FlambdaReaperCallingConventionsProofs.derive_cannot_change_least
                 _ _))
           (schedule_apply_widgets _ _ _ Hslots Hsched Hwidgets)).
Qed.

Theorem schedule_rebuild_unbox_refines_observably :
  schedule_rebuild_unbox_refines_observably_statement.
Proof.
  intros flag is_local u e T max_unbox_size lambda_lifting
    preserve_direct_calls Hslots Hlocal Hfrag Hstatic Hkinded Hwf Hexits
    Hsched Hunboxing Hreads.
  exact (FlambdaReaperUnboxingRefinesProofs.rebuild_unbox_refines_observably
           flag is_local u e T
           (derive_cannot_change (traverse_unit flag u e) T)
           (derive_dominated T)
           (least_to_unbox is_local (traverse_unit flag u e) T max_unbox_size
              lambda_lifting)
           preserve_direct_calls Hslots Hlocal Hfrag Hstatic Hkinded Hwf
           Hexits (proj2 Hsched) (schedule_field_used_exact _ _ _ Hsched)
           Hunboxing
           (schedule_unboxed_reads _ _ _ _ _ _ Hsched Hreads)).
Qed.

(* With [Auto], the traversal passes the check of the graph. *)
Theorem schedule_rebuild_cc_auto_refines_observably :
  schedule_rebuild_cc_auto_refines_observably_statement.
Proof.
  intros is_local u e T preserve_direct_calls Hslots Hlocal Hfrag Hstatic
    Hkinded Hwf Hexits Hsched.
  exact (schedule_rebuild_cc_refines_observably Auto is_local u e T
           preserve_direct_calls Hslots Hlocal Hfrag Hstatic Hkinded Hwf
           Hexits Hsched (L.traverse_widgets_read_only u e)).
Qed.

(* A unit that binds each variable once passes the check of the graph,
   for any tables closed under the rules. *)
Theorem schedule_rebuild_unbox_bound_once_observably :
  schedule_rebuild_unbox_bound_once_observably_statement.
Proof.
  intros flag is_local u e T max_unbox_size lambda_lifting
    preserve_direct_calls Hslots Hlocal Hfrag Hstatic Hkinded Hwf Hexits
    Hbound Hsched Hunboxing.
  apply (schedule_rebuild_unbox_refines_observably flag is_local); auto.
  exact (L.bound_once_reads_read_only flag is_local u e T _ Hslots Hbound
           (proj2 Hsched) Hunboxing).
Qed.
