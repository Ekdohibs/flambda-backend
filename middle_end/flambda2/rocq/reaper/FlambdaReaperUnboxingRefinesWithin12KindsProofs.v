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

(* The proofs of FlambdaReaperUnboxingRefinesWithin12KindsSpec.v. Nothing
   here needs review.

   [nonvalue_unused_of_isolated]: by induction on [derivable], a variable
   of [NV] has no usages ([nv_claim_holds]): a usage of a node is of a
   read of it or of a call given it (none, by [nonvalue_isolated]), or of
   a node that it is aliased into, and every rule that derives an alias
   from a variable of [NV] derives it into a variable of [NV] (an input
   alias or a propagate) or is not met (an alias on any source, a field
   or an argument of [NV], a local field). The parameters of handlers of
   kind [Region] or [Rec_info] are among the variables of
   [unit_nonvalue_vars] ([params_of_vars]).

   [plain_nonvalue_isolated] is
   FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs.plain_isolated;
   the statements of the class follow from those of
   FlambdaReaperUnboxingRefinesWithin12Proofs.v and
   FlambdaReaperUnboxingRefinesWithin12ArgsProofs.v, and the examples are
   computed. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec
  FlambdaSemanticsSpec FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec
  FlambdaReaperUnboxingRefinesWithin12KindsSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs FlambdaReaperFlowProofs
  FlambdaReaperUnboxingRefinesWithin11Proofs
  FlambdaReaperUnboxingRefinesWithin12Proofs
  FlambdaReaperUnboxingRefinesWithin12ArgsProofs
  FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation least_derivable := least_derivable (only parsing).
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module W11P.
  Import FlambdaReaperUnboxingRefinesWithin11Proofs.
  Abbreviation no_escaping := no_escaping (only parsing).
End W11P.
Module W12P.
  Import FlambdaReaperUnboxingRefinesWithin12Proofs.
  Abbreviation plain_returns_unused_nonvalue :=
    plain_returns_unused_nonvalue (only parsing).
  Abbreviation plain_read_nonvalue_least :=
    plain_read_nonvalue_least (only parsing).
  Abbreviation plain_nonvalue_flow3_refines_cc :=
    plain_nonvalue_flow3_refines_cc (only parsing).
  Abbreviation plain_nonvalue_flow3_observably_local :=
    plain_nonvalue_flow3_observably_local (only parsing).
  Abbreviation plain_nonvalue_flow3_refines_observably :=
    plain_nonvalue_flow3_refines_observably (only parsing).
  Abbreviation plain_nonvalue_never_refines_cc :=
    plain_nonvalue_never_refines_cc (only parsing).
  Abbreviation plain_nonvalue_never_observably_local :=
    plain_nonvalue_never_observably_local (only parsing).
  Abbreviation plain_nonvalue_never_refines_observably :=
    plain_nonvalue_never_refines_observably (only parsing).
End W12P.
Module W12AP.
  Import FlambdaReaperUnboxingRefinesWithin12ArgsProofs.
  Abbreviation plain_read_nonvalue_poisoned :=
    plain_read_nonvalue_poisoned (only parsing).
End W12AP.
Module KTP.
  Import FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs.
  Abbreviation plain_isolated := plain_isolated (only parsing).
End KTP.

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* Splits a conjunction of tests. *)
Ltac split_tests H :=
  repeat match type of H with
  | (_ && _) = true =>
    let H' := fresh H in apply andb_true_iff in H as [H H']
  end.

Lemma forallb_at {A : Type} (p : A -> bool) (l : list A) (x : A) :
  forallb p l = true -> x ∈ l -> p x = true.
Proof. intros H Hx. rewrite forallb_forall in H. exact (H x Hx). Qed.

(* ======================================================================== *)
(* The variables of [NV] have no usages                                     *)
(* ======================================================================== *)

(* The variables of [NV] have no usages in tables in which no node of
   [NV] has a usage. *)
Lemma no_usages_nv_of_claims (T : tables) (NV : list variable) :
  (∀ n u, s_usages (solution_of_tables T) n u = true ->
     nv_node NV n = true -> False) ->
  ∀ x, among x NV = true -> no_usages T (Node_variable x) = true.
Proof.
  intros Hc x Hx. unfold no_usages. apply forallb_forall. intros [y u] Hin.
  cbv beta iota. destruct (node_eqb y (Node_variable x)) eqn:E;
    [ | reflexivity ].
  exfalso. apply node_eqb_eq in E. subst y.
  apply (Hc (Node_variable x) u); [ | exact Hx ].
  change (mem_pair (Node_variable x) u (t_usages T) = true).
  apply mem_pair_In. exact Hin.
Qed.

Section Isolated.

Variable F : facts.
Variable T : tables.
Hypothesis Hleast : least_solution (fun _ => false) F T.
Variable NV : list variable.
Hypothesis Hiso : nonvalue_isolated NV F = true.

Local Abbreviation Sol := (solution_of_tables T).
Local Abbreviation D := (derivable (fun _ => false) (graph_of_facts F) Sol).

Lemma iso_nv :
  (∀ t f b, (t, f, b) ∈ f_accessor F -> nv_node NV b = false)
  ∧ (∀ fr i b, (fr, i, b) ∈ f_argument F -> nv_node NV fr = false)
  ∧ (∀ fr i b, (fr, i, b) ∈ f_argument F -> nv_node NV b = false)
  ∧ (∀ t fr, (t, fr) ∈ f_alias F -> nv_node NV fr = true ->
       nv_node NV t = true)
  ∧ (∀ c t fr, (c, t, fr) ∈ f_propagate F -> nv_node NV fr = true ->
       nv_node NV t = true)
  ∧ (∀ c t fr, (c, t, fr) ∈ f_alias_if_any_source F ->
       nv_node NV fr = false)
  ∧ (∀ b f fr, (b, f, fr) ∈ f_constructor F -> nv_node NV fr = false).
Proof.
  pose proof Hiso as H. unfold nonvalue_isolated in H. split_tests H.
  repeat split.
  - intros t f b Hin. pose proof (forallb_at _ _ _ H Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros fr i b Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    apply negb_true_iff, orb_false_iff in E. exact (proj1 E).
  - intros fr i b Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    apply negb_true_iff, orb_false_iff in E. exact (proj2 E).
  - intros t fr Hin Hn. pose proof (forallb_at _ _ _ H3 Hin) as E.
    cbn beta iota in E. rewrite Hn in E. exact E.
  - intros c t fr Hin Hn. pose proof (forallb_at _ _ _ H2 Hin) as E.
    cbn beta iota in E. rewrite Hn in E. exact E.
  - intros c t fr Hin. pose proof (forallb_at _ _ _ H1 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros b f fr Hin. pose proof (forallb_at _ _ _ H0 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
Qed.

(* An alias derived from a variable of [NV] is into a variable of [NV]. *)
Lemma alias_nv (t fr : node) :
  D (Atom_alias t fr) -> nv_node NV fr = true -> nv_node NV t = true.
Proof.
  destruct iso_nv as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Hd Hn. inversion Hd; subst; unfold_rels.
  - eapply Ial; eassumption.
  - eapply Ip; eassumption.
  - match goal with
    | H : (_, _, _) ∈ f_alias_if_any_source F |- _ =>
      rewrite (Ii _ _ _ H) in Hn
    end.
    discriminate Hn.
  - match goal with
    | H : (_, _, _) ∈ f_constructor F |- _ => rewrite (Ic _ _ _ H) in Hn
    end.
    discriminate Hn.
  - discriminate.
  - match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hn
    end.
    discriminate Hn.
  - match goal with
    | H : (_, _, _) ∈ f_constructor F |- _ => rewrite (Ic _ _ _ H) in Hn
    end.
    discriminate Hn.
  - discriminate.
  - exfalso. eapply W11P.no_escaping; eassumption.
  - match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hn
    end.
    discriminate Hn.
Qed.

Definition nv_claim (a : atom) : Prop :=
  match a with
  | Atom_usages n _ => nv_node NV n = true -> False
  | _ => True
  end.

Lemma nv_claim_holds (a : atom) : D a -> nv_claim a.
Proof.
  destruct iso_nv as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Hd. induction Hd; cbn [nv_claim] in *; try exact I;
    intros Hn; unfold_rels.
  - match goal with
    | H : (_, _, _) ∈ f_accessor F |- _ => rewrite (Ia _ _ _ H) in Hn
    end.
    discriminate Hn.
  - match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig2 _ _ _ H) in Hn
    end.
    discriminate Hn.
  - match goal with
    | Hal : derivable _ _ _ (Atom_alias _ _),
      IH : nv_node NV _ = true -> False |- _ =>
      exact (IH (alias_nv _ _ Hal Hn))
    end.
Qed.

Lemma no_usages_nv (x : variable) :
  among x NV = true -> no_usages T (Node_variable x) = true.
Proof.
  apply (no_usages_nv_of_claims T NV). intros n u Hu.
  exact (nv_claim_holds (Atom_usages n u)
           (LP.least_derivable _ F T Hleast (Atom_usages n u) Hu)).
Qed.

End Isolated.

(* The parameters of handlers of other kinds than values are variables of
   [nonvalue_vars]. *)
Lemma params_of_vars (P : variable -> bool) :
  (∀ e, (∀ x, x ∈ nonvalue_vars e -> P x = true) ->
     params_ok (fun x kind => value_or_naked kind || P x) e = true)
  ∧ (∀ h, (∀ x, x ∈ nonvalue_handler_vars h -> P x = true) ->
       handler_params_ok (fun x kind => value_or_naked kind || P x) h
       = true).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => (∀ x, x ∈ nonvalue_vars e -> P x = true) ->
              params_ok (fun x kind => value_or_naked kind || P x) e = true)
           (fun h => (∀ x, x ∈ nonvalue_handler_vars h -> P x = true) ->
              handler_params_ok (fun x kind => value_or_naked kind || P x) h
              = true)).
  - intros x kind d body IH HP. cbn [params_ok]. apply IH.
    intros y Hy. apply HP. cbn [nonvalue_vars]. apply in_or_app. right.
    exact Hy.
  - intros bindings body _ IH HP. exact (IH HP).
  - intros k h body IHh IH HP. cbn [params_ok]. cbn [nonvalue_vars] in HP.
    rewrite IHh, IH; [ reflexivity | | ]; intros y Hy; apply HP;
      apply in_or_app; [ right | left ]; exact Hy.
  - intros handlers body IHh IH HP. cbn [params_ok].
    cbn [nonvalue_vars] in HP. rewrite IH, andb_true_r.
    + apply forallb_forall. intros [k h] Hin. apply (IHh k h Hin).
      intros y Hy. apply HP. apply in_or_app. left. apply in_flat_map.
      exists (k, h). split; [ exact Hin | exact Hy ].
    + intros y Hy. apply HP. apply in_or_app. right. exact Hy.
  - intros; reflexivity.
  - intros; reflexivity.
  - intros; reflexivity.
  - intros; reflexivity.
  - intros params md hb IH HP. cbn [handler_params_ok].
    cbn [nonvalue_handler_vars] in HP. rewrite IH, andb_true_r.
    + apply forallb_forall. intros [x kind] Hin.
      destruct (value_or_naked kind) eqn:Ek; [ reflexivity | ].
      cbn [orb]. apply HP. apply in_or_app. left.
      apply in_map_iff. exists (x, kind). split; [ reflexivity | ].
      apply filter_In. split; [ exact Hin | rewrite Ek; reflexivity ].
    + intros y Hy. apply HP. apply in_or_app. right. exact Hy.
Qed.

(* [nonvalue_unused_ok] where the variables of other kinds than values
   have no usages. *)
Lemma nonvalue_unused_of_no_usages (T : tables) (e : expr) :
  (∀ x, among x (unit_nonvalue_vars e) = true ->
     no_usages T (Node_variable x) = true) ->
  nonvalue_unused_ok T e = true.
Proof.
  intros Hno. unfold nonvalue_unused_ok.
  assert (HP : ∀ x, x ∈ unit_nonvalue_vars e ->
                 no_usages T (Node_variable x) = true).
  { intros x Hx. apply Hno. apply among_In. exact Hx. }
  destruct (params_of_vars (fun x => no_usages T (Node_variable x)))
    as [He _].
  destruct e; try (apply He; exact HP).
  cbn [unit_params_ok]. cbn [unit_nonvalue_vars] in HP.
  apply andb_true_iff; split.
  - apply forallb_forall. intros b Hb.
    destruct b as [id c | id | s k]; try reflexivity. apply He.
    intros x Hx. apply HP. apply in_or_app. left. apply in_flat_map.
    exists (Bind_code id c). split; [ exact Hb | exact Hx ].
  - apply He. intros x Hx. apply HP. apply in_or_app. right. exact Hx.
Qed.

Theorem nonvalue_unused_of_isolated : nonvalue_unused_of_isolated_statement.
Proof.
  intros F T e HL Hiso.
  exact (nonvalue_unused_of_no_usages T e (no_usages_nv F T HL _ Hiso)).
Qed.

(* ======================================================================== *)
(* The class                                                                *)
(* ======================================================================== *)

Theorem plain_nonvalue_isolated : plain_nonvalue_isolated_statement.
Proof. exact KTP.plain_isolated. Qed.

Theorem plain_kinded_nonvalue : plain_kinded_nonvalue_statement.
Proof.
  intros flag u e T Hpu HL Hk.
  exact (nonvalue_unused_of_isolated _ T e HL
           (KTP.plain_isolated flag u e Hpu Hk)).
Qed.

Theorem plain_returns_unused_kinded : plain_returns_unused_kinded_statement.
Proof.
  intros flag u e T pdc Hpu Hpr HL Hk.
  exact (W12P.plain_returns_unused_nonvalue flag u e T pdc Hpu Hpr HL
           (plain_kinded_nonvalue flag u e T Hpu HL Hk)).
Qed.

Theorem plain_read_kinded_least : plain_read_kinded_least_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HL Hk.
  exact (W12P.plain_read_nonvalue_least flag u e T cannot_change pdc Hpu Hcc
           Hpr Hkept HL (plain_kinded_nonvalue flag u e T Hpu HL Hk)).
Qed.

Ltac from_nonvalue_nr thm :=
  intros flag u e T cannot_change dominated to_unbox pdc nr; intros;
  apply (thm flag u e T cannot_change dominated to_unbox pdc nr);
  try assumption; apply (plain_kinded_nonvalue flag u e T); assumption.

Ltac from_nonvalue thm :=
  intros flag u e T cannot_change dominated to_unbox pdc; intros;
  apply (thm flag u e T cannot_change dominated to_unbox pdc);
  try assumption; apply (plain_kinded_nonvalue flag u e T); assumption.

Theorem plain_kinded_flow3_refines_cc :
  plain_kinded_flow3_refines_cc_statement.
Proof. from_nonvalue_nr W12P.plain_nonvalue_flow3_refines_cc. Qed.

Theorem plain_kinded_flow3_observably_local :
  plain_kinded_flow3_observably_local_statement.
Proof. from_nonvalue_nr W12P.plain_nonvalue_flow3_observably_local. Qed.

Theorem plain_kinded_flow3_refines_observably :
  plain_kinded_flow3_refines_observably_statement.
Proof. from_nonvalue_nr W12P.plain_nonvalue_flow3_refines_observably. Qed.

Theorem plain_kinded_never_refines_cc :
  plain_kinded_never_refines_cc_statement.
Proof. from_nonvalue W12P.plain_nonvalue_never_refines_cc. Qed.

Theorem plain_kinded_never_observably_local :
  plain_kinded_never_observably_local_statement.
Proof. from_nonvalue W12P.plain_nonvalue_never_observably_local. Qed.

Theorem plain_kinded_never_refines_observably :
  plain_kinded_never_refines_observably_statement.
Proof. from_nonvalue W12P.plain_nonvalue_never_refines_observably. Qed.

Theorem plain_read_kinded_poisoned : plain_read_kinded_poisoned_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr Hcnc HL Hk Hnu.
  pose proof (plain_kinded_nonvalue flag u e T Hpu HL Hk) as Hvu.
  exact (W12AP.plain_read_nonvalue_poisoned flag u e T cannot_change pdc Hpu
           Hcc Hpr Hdr Hcnc HL Hvu
           (W12P.plain_returns_unused_nonvalue flag u e T pdc Hpu Hpr HL Hvu)
           Hnu).
Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Theorem kinded_examples : kinded_examples_statement.
Proof.
  unfold kinded_examples_statement. cbv zeta.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  { unfold plain_no_constants.
    split; [ vm_compute; reflexivity | ].
    split; [ intros id Hid; vm_compute in Hid; discriminate Hid | ].
    split; [ vm_compute; reflexivity | ].
    split; [ vm_compute; reflexivity | ].
    split; [ apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity
           | ].
    vm_compute; reflexivity. }
  repeat split; vm_compute; reflexivity.
Qed.
