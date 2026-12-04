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

(* The proofs of FlambdaReaperNoLeastSpec.v. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperUnboxing FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaReaperNoLeast FlambdaReaperNoLeastSpec.
From OxCamlFlambda2 Require FlambdaReaperSolutionProofs
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesClosuresPairedSpec.
Import ListNotations.

Module P.
  Import FlambdaReaperSolutionProofs.
  Abbreviation node_eqb_refl := node_eqb_refl (only parsing).
  Abbreviation node_eqb_eq := node_eqb_eq (only parsing).
  Abbreviation field_eqb_refl := field_eqb_refl (only parsing).
  Abbreviation mem_node_In := mem_node_In (only parsing).
  Abbreviation mem_pair_In := mem_pair_In (only parsing).
  Abbreviation mem_field_node_In := mem_field_node_In (only parsing).
  Abbreviation check_closed_sound := check_closed_sound (only parsing).
End P.

Module X.
  Import FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample.
  Abbreviation facts := facts (only parsing).
  Abbreviation tables := tables (only parsing).
End X.

Module L.
  Import FlambdaReaperLeastProofs.
  Abbreviation derivable_mono := derivable_mono (only parsing).
  Abbreviation derivable_holds := derivable_holds (only parsing).
  Abbreviation saturate_derivable := saturate_derivable (only parsing).
  Abbreviation empty_tables_derivable := empty_tables_derivable
    (only parsing).
  Abbreviation check_least_sound := check_least_sound (only parsing).
End L.

(* ======================================================================== *)
(* Tables closed with separate guards hold what the rules derive            *)
(* ======================================================================== *)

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
  end.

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

(* [U], closed under the rules with the guards read off [Tg], holds
   every tuple that they derive with those guards. *)
Lemma closed_with_complete (is_local : field -> bool) (F : facts)
    (Tg U : tables) (a : atom) :
  closed_with is_local F Tg U = true ->
  derivable is_local (graph_of_facts F) (solution_of_tables Tg) a ->
  holds (solution_of_tables U) a = true.
Proof.
  intros Hc Hd. unfold closed_with in Hc.
  apply andb_true_iff in Hc as [Hc Hfu]. apply andb_true_iff in Hc as [Hc Hef].
  apply andb_true_iff in Hc as [Hc Hrf]. apply andb_true_iff in Hc as [Hc Hso].
  apply andb_true_iff in Hc as [Hc Hus]. apply andb_true_iff in Hc as [Hc Hhs].
  apply andb_true_iff in Hc as [Hc Hhu]. apply andb_true_iff in Hc as [Hc Has].
  apply andb_true_iff in Hc as [Hal Hau].
  rewrite forallb_forall in Hfu, Hef, Hrf, Hso, Hus, Hhs, Hhu, Has, Hal, Hau.
  induction Hd; unfold_rels; add_mems;
  first
    [ eapply (Hal (_, _)); unfold new_alias; in_search
    | eapply Hau; unfold new_any_usage; in_search
    | eapply Has; unfold new_any_source; in_search
    | eapply Hhu; unfold new_has_usage; in_search
    | eapply Hhs; unfold new_has_source; in_search
    | eapply (Hus (_, _)); unfold new_usages; in_search
    | eapply (Hso (_, _)); unfold new_sources; in_search
    | eapply (Hrf (_, _)); unfold new_reading_field; in_search
    | eapply (Hef (_, _)); unfold new_escaping_field; in_search
    | eapply (Hfu (_, _)); unfold new_field_used; in_search ].
Qed.

(* ======================================================================== *)
(* No least solution                                                        *)
(* ======================================================================== *)

(* Every [any_usage] and [any_source] of [A] is one of [B]: every guard
   false in [A] is false in [B]. *)
Definition tops_le (A B : tables) : Prop :=
  (∀ x, mem_node x (t_any_usage A) = true ->
        mem_node x (t_any_usage B) = true)
  ∧ (∀ x, mem_node x (t_any_source A) = true ->
          mem_node x (t_any_source B) = true).

Section Bounds.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Hypothesis Hleast : least_solution is_local F T.

(* A least solution is within the tables closed under the rules with
   guards false in it. *)
Lemma least_within (Tg U : tables) (a : atom) :
  tops_le Tg T -> closed_with is_local F Tg U = true ->
  holds (solution_of_tables T) a = true ->
  holds (solution_of_tables U) a = true.
Proof.
  intros [Hu Hs] Hc Ha. destruct Hleast as [_ Hder].
  apply (closed_with_complete is_local F Tg U a Hc).
  apply (L.derivable_mono is_local (graph_of_facts F)
           (solution_of_tables T) (solution_of_tables Tg));
    [ exact Hu | exact Hs | exact (Hder a Ha) ].
Qed.

(* A least solution holds the tuples that the rules derive with guards
   false where it has them false. *)
Lemma least_holds_derived (Tg : tables) (fuel : nat) (a : atom) :
  tops_le T Tg ->
  holds (solution_of_tables (derived_with is_local F fuel Tg)) a = true ->
  holds (solution_of_tables T) a = true.
Proof.
  intros [Hu Hs] Ha. destruct Hleast as [Hcl _].
  apply (L.derivable_holds is_local (graph_of_facts F)
           (solution_of_tables T)).
  - exact (P.check_closed_sound is_local F T Hcl).
  - apply (L.derivable_mono is_local (graph_of_facts F)
             (solution_of_tables Tg) (solution_of_tables T));
      [ exact Hu | exact Hs | ].
    apply (L.saturate_derivable is_local F Tg fuel empty_tables);
      [ intros a' Ha'; exact (L.empty_tables_derivable _ _ _ _ Ha')
      | exact Ha ].
Qed.

End Bounds.

Lemma mem_node_filter (x m : node) (l : list node) :
  mem_node x l = true -> node_eqb m x = false ->
  mem_node x (filter (fun y => negb (node_eqb m y)) l) = true.
Proof.
  intros Hx Hm. apply P.mem_node_In. apply filter_In. split.
  - apply P.mem_node_In. exact Hx.
  - rewrite Hm. reflexivity.
Qed.

Theorem check_no_least_sound : check_no_least_sound_statement.
Proof.
  intros is_local F m fuel Hc T Hleast.
  unfold check_no_least in Hc. cbv zeta in Hc.
  set (U0 := derived_with is_local F fuel empty_tables) in Hc.
  set (L1 := derived_with is_local F fuel U0) in Hc.
  set (V := derived_with is_local F fuel (with_any_usage m L1)) in Hc.
  set (W := derived_with is_local F fuel (without_any_usage m U0)) in Hc.
  apply andb_true_iff in Hc as [Hc HW].
  apply andb_true_iff in Hc as [Hc HV].
  apply andb_true_iff in Hc as [HU0 HcV].
  (* [T] is within [U0]. *)
  assert (Hup : ∀ a, holds (solution_of_tables T) a = true ->
                     holds (solution_of_tables U0) a = true).
  { intros a Ha.
    apply (least_within is_local F T Hleast empty_tables U0 a);
      [ split; intros x Hx; cbv in Hx; discriminate Hx
      | exact HU0 | exact Ha ]. }
  (* [T] holds [L1]. *)
  assert (Hlow : ∀ a, holds (solution_of_tables L1) a = true ->
                      holds (solution_of_tables T) a = true).
  { intros a Ha.
    apply (least_holds_derived is_local F T Hleast U0 fuel a);
      [ | exact Ha ].
    split; intros x Hx.
    - exact (Hup (Atom_any_usage x) Hx).
    - exact (Hup (Atom_any_source x) Hx). }
  destruct (mem_node m (t_any_usage T)) eqn:Em.
  - assert (Hle : tops_le (with_any_usage m L1) T).
    { split; intros x Hx; cbn [with_any_usage t_any_usage t_any_source]
        in Hx.
      - unfold mem_node in Hx. cbn [existsb] in Hx.
        apply orb_true_iff in Hx as [Hx | Hx].
        + apply P.node_eqb_eq in Hx. subst x. exact Em.
        + exact (Hlow (Atom_any_usage x) Hx).
      - exact (Hlow (Atom_any_source x) Hx). }
    pose proof (least_within is_local F T Hleast _ V (Atom_any_usage m)
                  Hle HcV Em) as H.
    change (mem_node m (t_any_usage V) = true) in H.
    rewrite H in HV. cbn in HV. discriminate HV.
  - assert (Hle : tops_le T (without_any_usage m U0)).
    { split; intros x Hx; cbn [without_any_usage t_any_usage t_any_source].
      - apply mem_node_filter; [ exact (Hup (Atom_any_usage x) Hx) | ].
        destruct (node_eqb m x) eqn:E; [ | reflexivity ].
        apply P.node_eqb_eq in E. subst x. rewrite Em in Hx.
        discriminate Hx.
      - exact (Hup (Atom_any_source x) Hx). }
    pose proof (least_holds_derived is_local F T Hleast _ fuel
                  (Atom_any_usage m) Hle HW) as H.
    change (mem_node m (t_any_usage T) = true) in H.
    rewrite Em in H. discriminate H.
Qed.

(* ======================================================================== *)
(* The examples                                                             *)
(* ======================================================================== *)

Abbreviation no_local := FlambdaReaperUnboxing.Examples.no_local
  (only parsing).

Lemma external_call_checked :
  forallb
    (fun ck =>
       check_no_least no_local (ExternalCallExample.facts ck)
         (ExternalCallExample.witness ck) 200)
    ExternalCallExample.calls
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem external_call_no_least : external_call_no_least_statement.
Proof.
  intros ck Hck T.
  pose proof external_call_checked as H. rewrite forallb_forall in H.
  exact (check_no_least_sound _ _ _ _ (H ck Hck) T).
Qed.

Lemma external_join_checked :
  forallb
    (fun ck =>
       check_no_least no_local (ExternalCallExample.join_facts ck)
         (Node_made 6%positive) 200)
    [Indirect_unknown_arity; Indirect_known_arity None]
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem external_join_no_least : external_join_no_least_statement.
Proof.
  intros ck Hck T.
  pose proof external_join_checked as H. rewrite forallb_forall in H.
  exact (check_no_least_sound _ _ _ _ (H ck Hck) T).
Qed.

(* The shape of the tables of the schedule, as one test. *)
Definition inflate_shape (F : facts) (T : tables) (w : node) : bool :=
  check_closed no_local F T && mem_node w (t_any_usage T)
  && mem_node (Node_variable 63%positive) (t_any_usage T)
  && existsb (fun p => node_eqb w (fst p)) (t_usages T).

Lemma inflate_shape_spec (F : facts) (T : tables) (w : node) :
  inflate_shape F T w = true ->
  check_closed no_local F T = true
  ∧ mem_node w (t_any_usage T) = true
  ∧ mem_node (Node_variable 63%positive) (t_any_usage T) = true
  ∧ existsb (fun p => node_eqb w (fst p)) (t_usages T) = true.
Proof.
  unfold inflate_shape. intros H.
  apply andb_true_iff in H as [H H4]. apply andb_true_iff in H as [H H3].
  apply andb_true_iff in H as [H1 H2]. auto.
Qed.

Lemma external_call_inflate_checked :
  forallb
    (fun ck =>
       inflate_shape (ExternalCallExample.facts ck)
         (ExternalCallExample.tables ck) (ExternalCallExample.witness ck))
    ExternalCallExample.calls
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem external_call_inflate : external_call_inflate_statement.
Proof.
  intros ck Hck.
  pose proof external_call_inflate_checked as H. rewrite forallb_forall in H.
  exact (inflate_shape_spec _ _ _ (H ck Hck)).
Qed.

(* The least solutions that FlambdaReaperLeast finds on the units with no
   external call. *)
Definition least_of (F : facts) : tables :=
  match compute_least no_local F 200 with
  | Some T => T
  | None => empty_tables
  end.

Theorem resolved_call_least : resolved_call_least_statement.
Proof.
  exists (least_of ExternalCallExample.resolved_facts).
  apply (L.check_least_sound _ _ 200). vm_compute. reflexivity.
Qed.

Theorem returned_closure_least : returned_closure_least_statement.
Proof.
  exists (least_of ExternalCallExample.returned_facts).
  apply (L.check_least_sound _ _ 200). vm_compute. reflexivity.
Qed.

Lemma external_closure_checked :
  check_no_least no_local X.facts (Node_made 17%positive) 200 = true.
Proof. vm_compute. reflexivity. Qed.

Theorem external_closure_no_least : external_closure_no_least_statement.
Proof.
  intros T. exact (check_no_least_sound _ _ _ _ external_closure_checked T).
Qed.

Lemma external_closure_inflate_checked :
  inflate_shape X.facts X.tables (Node_made 17%positive) = true.
Proof. vm_compute. reflexivity. Qed.

Theorem external_closure_inflate : external_closure_inflate_statement.
Proof. exact (inflate_shape_spec _ _ _ external_closure_inflate_checked). Qed.
