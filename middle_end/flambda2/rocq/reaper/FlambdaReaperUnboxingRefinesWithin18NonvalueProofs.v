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

(* [plain_read_nonvalue_statement] and
   [plain_returns_unused_nonvalue_statement] of
   FlambdaReaperUnboxingRefinesWithin12Spec.v, and
   [nonvalue_unused_of_isolated_statement] and
   [plain_kinded_nonvalue_statement] of
   FlambdaReaperUnboxingRefinesWithin12KindsSpec.v, for the tables of the
   compiler's schedule. Nothing here needs review.

   [sched_plain_read_nonvalue_gen] is [plain_read_nonvalue_g] of
   FlambdaReaperUnboxingRefinesWithin12Proofs.v, given the facts of the
   tables of the schedule (FlambdaReaperUnboxingRefinesWithin18ValuedProofs
   .sched_tables_ok). The other proofs are those of
   FlambdaReaperUnboxingRefinesWithin12Proofs.v and
   FlambdaReaperUnboxingRefinesWithin12KindsProofs.v with the lemmas for
   the tables of the schedule of
   FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v,
   FlambdaReaperUnboxingRefinesWithin18ReturnsProofs.v and
   FlambdaReaperUnboxingRefinesWithin18NuReadsProofs.v; the claims proved
   by induction on the derivations of the tuples ([ret_claim_holds], and
   [nv_claim_holds] with [alias_nv]: a usage of a variable of a kind other
   than values, or an alias from it, is concluded by no rule) read no
   guard, and go through by an induction on the stages of the
   schedule. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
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
  FlambdaReaperUnboxingRefinesWithin12KindsSpec FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin10Proofs
  FlambdaReaperUnboxingRefinesWithin11Proofs
  FlambdaReaperUnboxingRefinesWithin12ShapeProofs
  FlambdaReaperUnboxingRefinesWithin12ReadsProofs
  FlambdaReaperWrapperShapeProofs
  FlambdaReaperFlowProofs FlambdaReaperScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesWithin12KindsProofs
  FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs
  FlambdaReaperUnboxingRefinesWithin18CalleesProofs
  FlambdaReaperUnboxingRefinesWithin18ReadsProofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin18ReturnsProofs
  FlambdaReaperUnboxingRefinesWithin18NuReadsProofs
  FlambdaReaperUnboxingRefinesWithin12Proofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W11P.
  Import FlambdaReaperUnboxingRefinesWithin11Proofs.
  Abbreviation plain_returns_isolated :=
    plain_returns_isolated (only parsing).
End W11P.

Module W18.
  Import FlambdaReaperUnboxingRefinesWithin18CalleesProofs.
  Abbreviation sched_plain_callees_used :=
    sched_plain_callees_used (only parsing).
End W18.
Module W18R.
  Import FlambdaReaperUnboxingRefinesWithin18ReadsProofs.
  Abbreviation sched_plain_unit_reads_rest :=
    sched_plain_unit_reads_rest (only parsing).
End W18R.
Module W12P.
  Import FlambdaReaperUnboxingRefinesWithin12Proofs.
  Abbreviation plain_read_nonvalue_g := plain_read_nonvalue_g (only parsing).
  Abbreviation no_usages_in := no_usages_in (only parsing).
End W12P.
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation sched_tables_ok := sched_tables_ok (only parsing).
End W18V.
Module W11G.
  Import FlambdaReaperUnboxingRefinesWithin11Proofs.
  Abbreviation dead_set := dead_set (only parsing).
  Abbreviation iso_parts := iso_parts (only parsing).
  Abbreviation dead_no_constructor := dead_no_constructor (only parsing).
  Abbreviation returns_unused_of_claims :=
    returns_unused_of_claims (only parsing).
End W11G.
Module W18T.
  Import FlambdaReaperUnboxingRefinesWithin18ReturnsProofs.
  Abbreviation sched_closed := sched_closed (only parsing).
  Abbreviation sched_no_escaping_in := sched_no_escaping_in (only parsing).
  Abbreviation sched_support := sched_support (only parsing).
  Abbreviation dead_no_usages := dead_no_usages (only parsing).
  Abbreviation dead_no_sources := dead_no_sources (only parsing).
  Abbreviation unread_no_usages := unread_no_usages (only parsing).
End W18T.
Module W18N.
  Import FlambdaReaperUnboxingRefinesWithin18NuReadsProofs.
  Abbreviation sched_plain_reads_nu := sched_plain_reads_nu (only parsing).
End W18N.
Module W12KP.
  Import FlambdaReaperUnboxingRefinesWithin12KindsProofs.
  Abbreviation iso_nv := iso_nv (only parsing).
  Abbreviation nv_claim := nv_claim (only parsing).
  Abbreviation no_usages_nv_of_claims :=
    no_usages_nv_of_claims (only parsing).
  Abbreviation nonvalue_unused_of_no_usages :=
    nonvalue_unused_of_no_usages (only parsing).
End W12KP.
Module KTP.
  Import FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs.
  Abbreviation plain_isolated := plain_isolated (only parsing).
End KTP.

Local Abbreviation consts := Node_all_constants.

(* ======================================================================== *)
(* The class with the parameters of other kinds with no usages            *)
(* ======================================================================== *)

(* [plain_read_nonvalue_statement] for the tables of the schedule. *)
Theorem sched_plain_read_nonvalue_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (args_kept (traverse_unit flag u e) (solution_of_tables T))
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  nonvalue_unused_ok T e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hco HL.
  exact (W12P.plain_read_nonvalue_g flag u e T cannot_change pdc Hpu Hcc Hpr
           Hco (W18V.sched_tables_ok _ _ HL)
           (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu Hcc
              Hpr HL)
           (FlambdaReaperUnboxingRefinesClosuresScheduleProofs
              .schedule_used_code_ids flag (fun _ => false) u e T
              W5P.no_local_slots HL)).
Qed.

(* ======================================================================== *)
(* The returns of the witnesses with no use                                 *)
(* ======================================================================== *)

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.


(* ======================================================================== *)
(* The returns of the witnesses with no use, in the tables of the schedule  *)
(* ======================================================================== *)

Section Returns.

Variable F : facts.
Variable T : tables.
Hypothesis Hsched : schedule_solution (fun _ => false) F T.

Local Abbreviation Sol := (solution_of_tables T).

Variable Dn : node -> Prop.
Hypothesis HDn : W11G.dead_set F T Dn.
Hypothesis Hiso : returns_isolated F = true.
Hypothesis Hrr :
  ∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
    s_has_usage Sol to_ = true ∨ is_return_node F to_ = true
    ∨ unread F to_ = true ∨ Dn w ∨ no_usages T to_ = true.

(* A usage of a node that [no_usages] accepts. *)
Lemma no_usages_derived (x u : node) :
  no_usages T x = true -> holds Sol (Atom_usages x u) = true -> False.
Proof.
  intros Hn Hh. cbn [holds solution_of_tables s_usages] in Hh.
  apply (W12P.no_usages_in T x u Hn). apply (proj1 (mem_pair_In _ _ _)).
  exact Hh.
Qed.

Definition ret_claim (a : atom) : Prop :=
  match a with
  | Atom_usages n _ =>
    is_return_node F n = true -> s_has_usage Sol n = false -> False
  | _ => True
  end.

Lemma ret_claim_holds (a : atom) : holds Sol a = true -> ret_claim a.
Proof.
  destruct (W11G.iso_parts F Hiso) as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           ret_claim); [ | exact (proj1 Hsched) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn [ret_claim] in *; try exact I; intros Hr Hn.
  - (* usages_accessor *)
    unfold_rels. rewrite (Ia _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_argument *)
    unfold_rels. rewrite (Ig2 _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_alias *)
    pose proof (IH (Atom_usages to_ usage) H0) as IH0. cbn [ret_claim] in IH0.
    pose proof (Hincl (Atom_usages to_ usage) H0) as Hut.
    pose proof (Hincl (Atom_alias to_ from) H2) as Hal. cbn [holds] in Hal.
    assert (Hnt : s_has_usage Sol to_ = false).
    { destruct (s_has_usage Sol to_) eqn:Et; [ | reflexivity ].
      pose proof (has_usage_alias _ _ _ (W18T.sched_closed F T Hsched) _ _
                    Et Hal) as Hf.
      cbn in Hf. cbn in Hn. congruence. }
    destruct (FlambdaReaperScheduleProofs.reached_support _ F U HU
                (Atom_alias to_ from) H2) as (f1 & s1 & V & _ & HVU & Hc1).
    assert (HVT : ∀ b : atom,
               holds (solution_of_tables V) b = true -> holds Sol b = true)
      by (intros b Hb; exact (Hincl b (HVU b Hb))).
    clear H H0 H1 H2 H3.
    inversion Hc1; subst;
      try (exfalso; eapply (W18T.sched_no_escaping_in F T Hsched V HVT);
           eassumption);
      unfold_rels.
    + match goal with
      | H : (_, _) ∈ f_alias F |- _ => rewrite (Ial _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_propagate F |- _ => rewrite (Ip _ _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_alias_if_any_source F |- _ =>
        rewrite (Ii _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_constructor_usage *)
      match goal with
      | Hc0 : (?b, ?rel, _) ∈ f_constructor F,
        Hu0 : mem_pair ?b ?bu (t_usages V) = true,
        Ha0 : (_, ?rel, ?bu) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_usages b bu) Hu0) as Hbu;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | [E | E]]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (W18T.unread_no_usages F T Hsched _ _ E Hut)
        | pose proof (W18T.dead_no_usages F T Hsched Dn HDn _ _ E Hbu) as Eb;
          rewrite <- Eb in E;
          exact (W11G.dead_no_constructor F T Dn HDn _ _ _ E Hc0)
        | exact (no_usages_derived _ _ E Hut) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_accessor_source *)
      match goal with
      | Hc0 : (?bs, ?rel, _) ∈ f_constructor F,
        Hs0 : mem_pair ?b ?bs (t_sources V) = true,
        Ha0 : (_, ?rel, ?b) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_sources b bs) Hs0) as Hbs;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | [E | E]]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (W18T.unread_no_usages F T Hsched _ _ E Hut)
        | exact (W18T.dead_no_sources F T Hsched Dn HDn _ _ E Hbs)
        | exact (no_usages_derived _ _ E Hut) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
Qed.

End Returns.

(* [returns_unused_of_set_nv] of
   FlambdaReaperUnboxingRefinesWithin12Proofs.v for the tables of the
   schedule. *)
Lemma sched_returns_unused_of_set_nv (F : facts) (T : tables)
    (Dn : node -> Prop) :
  schedule_solution (fun _ => false) F T ->
  returns_isolated F = true ->
  W11G.dead_set F T Dn ->
  (∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
     s_has_usage (solution_of_tables T) to_ = true
     ∨ is_return_node F to_ = true ∨ unread F to_ = true ∨ Dn w
     ∨ no_usages T to_ = true) ->
  returns_unused_ok F T = true.
Proof.
  intros Hsched Hiso HDn Hrr. apply W11G.returns_unused_of_claims.
  intros n y Hu.
  exact (ret_claim_holds F T Hsched Dn HDn Hiso Hrr (Atom_usages n y) Hu).
Qed.

(* [plain_returns_unused_nonvalue_statement] for the tables of the
   schedule. *)
Theorem sched_plain_returns_unused_nonvalue_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  nonvalue_unused_ok T e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr HL Hvu.
  destruct (W18N.sched_plain_reads_nu (no_usages T) flag u e T pdc Hpu Hpr
              HL Hvu)
    as (Dn & HDn & Hrr).
  exact (sched_returns_unused_of_set_nv _ T Dn HL
           (W11P.plain_returns_isolated flag u e Hpu) HDn Hrr).
Qed.


(* ======================================================================== *)
(* The variables of other kinds than values have no usages                  *)
(* ======================================================================== *)

Lemma forallb_at {A : Type} (p : A -> bool) (l : list A) (x : A) :
  forallb p l = true -> x ∈ l -> p x = true.
Proof. intros H Hx. rewrite forallb_forall in H. exact (H x Hx). Qed.

Ltac split_tests H :=
  repeat match type of H with
  | (_ && _) = true =>
    let H' := fresh H in apply andb_true_iff in H as [H H']
  end.

Section Isolated.

Variable F : facts.
Variable T : tables.
Hypothesis Hleast : schedule_solution (fun _ => false) F T.
Variable NV : list variable.
Hypothesis Hiso : nonvalue_isolated NV F = true.

Local Abbreviation Sol := (solution_of_tables T).

(* An alias from a variable of [NV] is into a variable of [NV]. *)
Lemma alias_nv (t fr : node) :
  holds Sol (Atom_alias t fr) = true -> nv_node NV fr = true ->
  nv_node NV t = true.
Proof.
  destruct (W12KP.iso_nv F NV Hiso) as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Hd Hn.
  destruct (W18T.sched_support F T Hleast _ Hd) as (f0 & s0 & V & HVT & Hc).
  inversion Hc; subst;
    try (exfalso; eapply (W18T.sched_no_escaping_in F T Hleast V HVT);
         eassumption);
    unfold_rels.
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
  - match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hn
    end.
    discriminate Hn.
Qed.

Lemma nv_claim_holds (a : atom) :
  holds Sol a = true -> W12KP.nv_claim NV a.
Proof.
  destruct (W12KP.iso_nv F NV Hiso) as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           (W12KP.nv_claim NV)); [ | exact (proj1 Hleast) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn;
    cbn [FlambdaReaperUnboxingRefinesWithin12KindsProofs.nv_claim] in *;
    try exact I; intros Hn.
  - unfold_rels. rewrite (Ia _ _ _ H0) in Hn. discriminate Hn.
  - unfold_rels. rewrite (Ig2 _ _ _ H0) in Hn. discriminate Hn.
  - exact (IH (Atom_usages to_ usage) H0
             (alias_nv _ _ (Hincl (Atom_alias to_ from) H2) Hn)).
Qed.

Lemma no_usages_nv (x : variable) :
  among x NV = true -> no_usages T (Node_variable x) = true.
Proof.
  apply (W12KP.no_usages_nv_of_claims T NV). intros n u Hu.
  exact (nv_claim_holds (Atom_usages n u) Hu).
Qed.

End Isolated.


(* [nonvalue_unused_of_isolated_statement] for the tables of the
   schedule. *)
Theorem sched_nonvalue_unused_of_isolated_gen (F : facts) (T : tables)
    (e : expr) :
  schedule_solution (fun _ => false) F T ->
  nonvalue_isolated (unit_nonvalue_vars e) F = true ->
  nonvalue_unused_ok T e = true.
Proof.
  intros HL Hiso.
  exact (W12KP.nonvalue_unused_of_no_usages T e (no_usages_nv F T HL _ Hiso)).
Qed.


(* [plain_kinded_nonvalue_statement] for the tables of the schedule. *)
Theorem sched_plain_kinded_nonvalue_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) :
  plain_unit e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  kinded_unit e = true ->
  nonvalue_unused_ok T e = true.
Proof.
  intros Hpu HL Hk.
  exact (sched_nonvalue_unused_of_isolated_gen _ T e HL
           (KTP.plain_isolated flag u e Hpu Hk)).
Qed.
