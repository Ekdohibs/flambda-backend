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

   The proofs there read of least tables that they are closed, the chains
   of aliases (FlambdaReaperUnboxingRefinesWithin18Proofs.v), and the rules
   that concluded an alias of a witness or of a widget, or any source of
   the witness, with the tuples they read
   (FlambdaReaperLeastProofs.alias_into, [any_source_into]); none reads
   the guard of the rule. Here the rule that concluded each tuple at a
   stage within the tables (FlambdaReaperScheduleProofs.reached_support)
   stands for the derivation ([sched_alias_into_ro],
   [sched_any_source_into_ro], [alias_of_witness]). *)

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
  Abbreviation sched_chain_any_source := sched_chain_any_source (only parsing).
  Abbreviation sched_chain_sources := sched_chain_sources (only parsing).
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

Lemma sched_chain_has_source (p q : node) :
  chain T p q -> s_has_source S q = true -> s_has_source S p = true.
Proof.
  pose proof sched_closed_m as Hc.
  induction 1 as [x | x y z Hxy Hch IH]; intros H; [ exact H | ].
  exact (has_source_alias _ _ _ Hc y x (IH H) Hxy).
Qed.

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

(* A node with any usage reads the code id off [w]: [w] has a use. *)
Lemma called_used (w : node) :
  witness_called F w = true -> s_has_usage S w = true.
Proof.
  pose proof sched_closed_m as Hc.
  unfold witness_called. intros H.
  apply existsb_exists in H as ([[c f] b] & Hin & H).
  apply andb_true_iff in H as [H Hu]. apply andb_true_iff in H as [Hf Hb].
  apply field_eqb_eq in Hf. apply node_eqb_eq in Hb. subst f b.
  apply mem_node_In in Hu.
  apply (has_usage_accessor _ _ _ Hc c Field_code_id_of_call_witness w);
    [ | exact Hin ].
  apply (has_usage_any _ _ _ Hc). exact (any_usage_input _ _ _ Hc c Hu).
Qed.

(* The witnesses that [w] reaches have no parameter number [i] with a
   use, where [w] is only an alias of [a], read off [n] with the field of
   known arity, and the mask of a call off [n] drops [i]. *)
Lemma no_chain (w a n b t : node) (i : nat) :
  check_widgets_read_only F = true ->
  In (a, known, n) (f_accessor F) ->
  only_from F w a ->
  known_mask_drops F S n i = true ->
  In (b, i, t) (f_parameter F) -> s_has_usage S t = true ->
  chain T w b -> False.
Proof.
  intros Hcw Hacc Ho Hm Hp Ht Hch.
  pose proof sched_closed_m as Hc.
  assert (Hro : LP.read_only F a known n true).
  { unfold check_widgets_read_only in Hcw. rewrite forallb_forall in Hcw.
    specialize (Hcw _ Hacc). cbv beta iota in Hcw.
    rewrite field_eqb_refl in Hcw.
    exact (LP.only_read_into_read_only _ _ _ _ _ Hcw). }
  unfold known_mask_drops, get_direct_sources in Hm.
  destruct (s_any_source S n) eqn:En; [ discriminate Hm | ].
  unfold get_field_sources in Hm.
  match type of Hm with
  | context [if ?c then _ else _] => destruct c eqn:Ey; [ discriminate Hm | ]
  end.
  cbn beta iota in Hm. apply negb_true_iff in Hm.
  assert (Hb : s_has_source S b = true)
    by exact (has_source_parameter _ _ _ Hc t i b Ht Hp).
  inversion Hch as [x Ex | x y z Hxy Hyb]; subst.
  { exact (of_parameter_base _ _ _ Ho i t Hp). }
  pose proof (alias_of_witness w a y Ho Hxy) as ->.
  inversion Hyb as [x Ex | x y' z Hay Hy'b]; subst.
  { exact (LP.ro_parameter_base _ _ _ _ _ Hro i t Hp). }
  assert (Hxs : ∃ x, In (x, known, y') (f_constructor F)
                     ∧ s_sources S n x = true).
  { destruct (sched_alias_into_ro a known n true Hro y' Hay)
      as [(x & Hx & Hu) | [(x & Hs & Hx) | [_ Has]]].
    - exists x. split; [ exact Hx | ].
      pose proof (W18P.sched_usages_chain F T HL _ _ Hu) as Hnx.
      cbn beta iota in Hnx.
      destruct (s_any_source S x) eqn:Ex.
      { rewrite (W18P.sched_chain_any_source F T HL n x Hnx Ex) in En.
        discriminate. }
      exact (W18P.sched_chain_sources F T HL n x x Hnx
               (sources_constructor _ _ _ Hc y' known x Hx Ex) En).
    - exists x. split; [ exact Hx | ].
      exact Hs.
    - pose proof Has as Has'.
      cbn [holds] in Has'. rewrite Has' in En. discriminate. }
  destruct Hxs as (x & Hx & Hsx).
  assert (Hys : s_has_source S y' = true)
    by exact (sched_chain_has_source y' b Hy'b Hb).
  assert (Hhx : s_has_source S x = true)
    by exact (has_source_constructor _ _ _ Hc y' known x Hys Hx).
  destruct (s_any_source S y') eqn:Eay.
  { apply not_true_iff_false in Ey. apply Ey.
    apply existsb_exists. exists (x, known, y'). split; [ exact Hx | ].
    cbn beta iota. rewrite Hsx, Hhx, field_eqb_refl, Eay. reflexivity. }
  destruct (s_any_source S b) eqn:Eab.
  { rewrite (W18P.sched_chain_any_source F T HL y' b Hy'b Eab) in Eay.
    discriminate. }
  assert (Hyb' : s_sources S y' b = true)
    by exact (W18P.sched_chain_sources F T HL y' b b Hy'b
                (sources_parameter _ _ _ Hc t i b Hp Eab) Eay).
  apply not_true_iff_false in Hm. apply Hm. unfold cofield_has_use.
  apply existsb_exists. exists (b, i, t). split; [ exact Hp | ].
  cbn beta iota. rewrite Nat.eqb_refl, Ht, !andb_true_r.
  apply existsb_exists. exists (x, known, y'). split; [ exact Hx | ].
  cbn beta iota. rewrite Hsx, Hhx, field_eqb_refl, Hyb', Hb. reflexivity.
Qed.

(* An argument given poison at a site that [site_dropped] accepts meets
   [poison_argument_ok]. *)
Lemma poison_argument_mask (f : node) (i : nat) (w : node) :
  check_widgets_read_only F = true ->
  In (f, i, w) (f_argument F) ->
  site_dropped F T i w = true ->
  poison_argument_ok F T consts i w = true.
Proof.
  intros Hcw Hin Hsd.
  unfold site_dropped in Hsd. apply andb_true_iff in Hsd as [Hsd Hcall].
  apply existsb_exists in Hsd as ([[a fl] n] & Hacc & Hsd).
  apply andb_true_iff in Hsd as [Hsd Hm].
  apply andb_true_iff in Hsd as [Hf Ho].
  apply field_eqb_eq in Hf. subst fl. apply witness_only_from_spec in Ho.
  unfold poison_argument_ok. rewrite node_eqb_refl. cbn [andb].
  apply andb_true_iff. split; [ apply andb_true_iff; split | ].
  - apply existsb_exists. exists (f, i, w). split; [ exact Hin | ].
    cbn beta iota. rewrite Nat.eqb_refl, node_eqb_refl. reflexivity.
  - exact (called_used w Hcall).
  - apply forallb_forall. intros [[b i'] t] Hp. cbv beta iota.
    destruct (s_has_usage S t) eqn:Ht.
    + destruct (Nat.eqb i' i) eqn:Ei; [ | reflexivity ].
      apply Nat.eqb_eq in Ei. subst i'.
      rewrite (W3P.P_usages F T b w), (W3P.P_sources F T w b).
      destruct (s_usages S b w) eqn:Eu.
      { exfalso.
        exact (no_chain w a n b t i Hcw Hacc Ho Hm Hp Ht
                 (W18P.sched_usages_chain F T HL b w Eu)). }
      destruct (s_sources S w b) eqn:Es.
      { exfalso.
        exact (no_chain w a n b t i Hcw Hacc Ho Hm Hp Ht
                 (W18P.sched_sources_chain F T HL w b Es)). }
      reflexivity.
    + assert (Ha : s_alias (solution_of_tables (poisoned_tables F T)) t consts
                   = true).
      { apply W3P.P_alias. right. split; [ reflexivity | ].
        apply W3P.in_unused. split; [ | exact Ht ].
        apply in_or_app. right. unfold nodes_of_facts.
        rewrite !in_app_iff. right; right; right; right; right; left.
        apply in_flat_map. exists (b, i', t).
        split; [ exact Hp | right; left; reflexivity ]. }
      rewrite Ha, orb_true_r. reflexivity.
Qed.

(* What [known_mask_drops] says. *)
Lemma mask_drops_spec (n : node) (i : nat) :
  known_mask_drops F S n i = true ->
  s_any_source S n = false
  ∧ (∀ x y, In (x, known, y) (f_constructor F) -> s_sources S n x = true ->
       s_has_source S x = true -> s_any_source S y = false).
Proof.
  intros Hm. unfold known_mask_drops, get_direct_sources in Hm.
  destruct (s_any_source S n) eqn:En; [ discriminate Hm | ].
  split; [ reflexivity | ].
  unfold get_field_sources in Hm.
  match type of Hm with
  | context [if ?c then _ else _] => destruct c eqn:Ey; [ discriminate Hm | ]
  end.
  intros x y Hx Hsx Hhx. destruct (s_any_source S y) eqn:Eay; [ | reflexivity ].
  apply not_true_iff_false in Ey. exfalso. apply Ey.
  apply existsb_exists. exists (x, known, y). split; [ exact Hx | ].
  cbn beta iota. rewrite Hsx, Hhx, field_eqb_refl, Eay. reflexivity.
Qed.

(* A witness with a parameter at the end of a chain from [w] is a source
   of what a source of [n] holds at the field of known arity. *)
Lemma reach_mask (w a n b t : node) (i j : nat) :
  check_widgets_read_only F = true ->
  In (a, known, n) (f_accessor F) ->
  only_from F w a ->
  known_mask_drops F S n i = true ->
  In (b, j, t) (f_parameter F) ->
  chain T w b ->
  ∃ x y, In (x, known, y) (f_constructor F) ∧ s_sources S n x = true
         ∧ s_sources S y b = true.
Proof.
  intros Hcw Hacc Ho Hm Hp Hch.
  pose proof sched_closed_m as Hc.
  destruct (mask_drops_spec n i Hm) as [En Hny].
  assert (Hro : LP.read_only F a known n true).
  { unfold check_widgets_read_only in Hcw. rewrite forallb_forall in Hcw.
    specialize (Hcw _ Hacc). cbv beta iota in Hcw.
    rewrite field_eqb_refl in Hcw.
    exact (LP.only_read_into_read_only _ _ _ _ _ Hcw). }
  inversion Hch as [x Ex | x y z Hxy Hyb]; subst.
  { exfalso. exact (of_parameter_base _ _ _ Ho j t Hp). }
  pose proof (alias_of_witness w a y Ho Hxy) as ->.
  inversion Hyb as [x Ex | x y' z Hay Hy'b]; subst.
  { exfalso. exact (LP.ro_parameter_base _ _ _ _ _ Hro j t Hp). }
  assert (Hxs : ∃ x, In (x, known, y') (f_constructor F)
                     ∧ s_sources S n x = true).
  { destruct (sched_alias_into_ro a known n true Hro y' Hay)
      as [(x & Hx & Hu) | [(x & Hs & Hx) | [_ Has]]].
    - exists x. split; [ exact Hx | ].
      pose proof (W18P.sched_usages_chain F T HL _ _ Hu) as Hnx.
      cbn beta iota in Hnx.
      destruct (s_any_source S x) eqn:Ex.
      { rewrite (W18P.sched_chain_any_source F T HL n x Hnx Ex) in En.
        discriminate. }
      exact (W18P.sched_chain_sources F T HL n x x Hnx
               (sources_constructor _ _ _ Hc y' known x Hx Ex) En).
    - exists x. split; [ exact Hx | ].
      exact Hs.
    - pose proof Has as Has'.
      cbn [holds] in Has'. rewrite Has' in En. discriminate. }
  destruct Hxs as (x & Hx & Hsx).
  exists x, y'. split; [ exact Hx | split; [ exact Hsx | ] ].
  destruct (s_any_source S y') eqn:Eay.
  { exfalso.
    assert (Hhy : s_has_source S y' = true)
      by exact (has_source_any _ _ _ Hc y' Eay).
    rewrite (Hny x y' Hx Hsx
               (has_source_constructor _ _ _ Hc y' known x Hhy Hx)) in Eay.
    discriminate. }
  destruct (s_any_source S b) eqn:Eab.
  { rewrite (W18P.sched_chain_any_source F T HL y' b Hy'b Eab) in Eay.
    discriminate. }
  exact (W18P.sched_chain_sources F T HL y' b b Hy'b
           (sources_parameter _ _ _ Hc t j b Hp Eab) Eay).
Qed.

(* The witness has no any source where the mask of its callee drops a
   position. *)
Lemma witness_no_any_source (w a n : node) (i : nat) :
  check_widgets_read_only F = true ->
  In (a, known, n) (f_accessor F) ->
  only_from F w a ->
  known_mask_drops F S n i = true ->
  s_any_source S w = false.
Proof.
  intros Hcw Hacc Ho Hm.
  pose proof sched_closed_m as Hc.
  destruct (mask_drops_spec n i Hm) as [En Hny].
  assert (Hro : LP.read_only F a known n true).
  { unfold check_widgets_read_only in Hcw. rewrite forallb_forall in Hcw.
    specialize (Hcw _ Hacc). cbv beta iota in Hcw.
    rewrite field_eqb_refl in Hcw.
    exact (LP.only_read_into_read_only _ _ _ _ _ Hcw). }
  destruct (s_any_source S w) eqn:Ew; [ exfalso | reflexivity ].
  (* What has any source and is aliased into [a]. *)
  assert (Ha : ∀ y', s_alias S a y' = true -> s_any_source S y' = true ->
                     False).
  { intros y' Hay Hy.
    destruct (sched_alias_into_ro a known n true Hro y' Hay)
      as [(x & Hx & Hu) | [(x & Hsx & Hx) | [_ Has]]].
    - pose proof (W18P.sched_usages_chain F T HL _ _ Hu) as Hnx.
      destruct (s_any_source S x) eqn:Ex.
      { rewrite (W18P.sched_chain_any_source F T HL n x Hnx Ex) in En.
        discriminate. }
      pose proof (W18P.sched_chain_sources F T HL n x x Hnx
                    (sources_constructor _ _ _ Hc y' known x Hx Ex) En)
        as Hsx.
      pose proof (has_source_any _ _ _ Hc y' Hy) as Hhy.
      rewrite (Hny x y' Hx Hsx
                 (has_source_constructor _ _ _ Hc y' known x Hhy Hx)) in Hy.
      discriminate.
    - pose proof (has_source_any _ _ _ Hc y' Hy) as Hhy.
      rewrite (Hny x y' Hx Hsx
                 (has_source_constructor _ _ _ Hc y' known x Hhy Hx)) in Hy.
      discriminate.
    - rewrite Has in En. discriminate. }
  destruct (SP.reached_support _ F T (proj1 HL) (Atom_any_source w) Ew)
    as (fs & ss & V & HV & Hincl & Hcn).
  inversion Hcn; subst; cbn [graph_of_facts g_any_source g_zero_alloc_source
    g_any_source_if_used g_parameter g_accessor g_use] in *;
    match goal with
    | H : In w (f_any_source F) |- _ => exact (of_any_source _ _ _ Ho H)
    | H : In w (f_zero_alloc_source F) |- _ =>
      exact (of_zero_alloc _ _ _ Ho H)
    | H : In (_, w) (f_any_source_if_used F) |- _ =>
      exact (of_if_used _ _ _ Ho _ H)
    | H : In (_, _, w) (f_parameter F) |- _ =>
      exact (of_parameter_to _ _ _ Ho _ _ H)
    | H : In (w, _, _) (f_accessor F) |- _ =>
      exact (of_accessor _ _ _ Ho _ _ H)
    | H : In (w, _) (f_use F) |- _ => exact (of_use _ _ _ Ho _ H)
    | Hal : s_alias _ w ?f = true, Hf : s_any_source _ ?f = true |- _ =>
      pose proof (alias_of_witness w a f Ho (Hincl (Atom_alias w f) Hal))
        as ->;
      destruct (sched_any_source_into_ro a known n true Hro
                  (Hincl (Atom_any_source a) Hf))
        as [(y' & Hay & Hy') | Hn];
      [ exact (Ha y' Hay Hy')
      | rewrite Hn in En; discriminate ]
    end.
Qed.

(* An argument given poison at a site that [site_dropped_unused] accepts
   meets what [poison_args_unused] asks there. *)
Lemma site_unused_mask (f : node) (i : nat) (w : node) :
  check_widgets_read_only F = true ->
  In (f, i, w) (f_argument F) ->
  site_dropped_unused F T i w = true ->
  site_unused_reached F T i w = true.
Proof.
  intros Hcw Hin Hsd.
  unfold site_dropped_unused in Hsd. apply andb_true_iff in Hsd as [Hsd Hcall].
  apply existsb_exists in Hsd as ([[a fl] n] & Hacc & Hsd).
  apply andb_true_iff in Hsd as [Hsd Hpu].
  apply andb_true_iff in Hsd as [Hsd Hm].
  apply andb_true_iff in Hsd as [Hf Ho'].
  apply field_eqb_eq in Hf. subst fl.
  pose proof (witness_only_from_spec _ _ _ Ho') as Ho.
  assert (Hsd' : site_dropped F T i w = true).
  { unfold site_dropped. rewrite Hcall, andb_true_r.
    apply existsb_exists. exists (a, known, n). split; [ exact Hacc | ].
    cbn beta iota. rewrite field_eqb_refl, Ho', Hm. reflexivity. }
  unfold site_unused_reached.
  rewrite (poison_argument_mask f i w Hcw Hin Hsd'). cbn [andb].
  apply andb_true_iff. split.
  - apply negb_true_iff.
    destruct (s_any_source (solution_of_tables (poisoned_tables F T)) w)
      eqn:E; [ exfalso | reflexivity ].
    apply W3P.P_any_source in E as [E | E].
    + rewrite (witness_no_any_source w a n i Hcw Hacc Ho Hm) in E.
      discriminate.
    + apply W3P.in_unused in E as [_ E].
      rewrite (called_used w Hcall) in E. discriminate.
  - apply forallb_forall. intros [[b i'] t] Hp. cbv beta iota.
    destruct (Nat.eqb i' i) eqn:Ei; [ | reflexivity ].
    apply Nat.eqb_eq in Ei. subst i'. cbn [andb].
    assert (Hch : (s_usages S b w && negb (s_any_usage S b)
                   || s_sources S w b) = true -> chain T w b).
    { intros H. apply orb_true_iff in H as [H | H].
      - apply andb_true_iff in H as [H _].
        exact (W18P.sched_usages_chain F T HL b w H).
      - exact (W18P.sched_sources_chain F T HL w b H). }
    destruct (s_usages S b w && negb (s_any_usage S b) || s_sources S w b)
      eqn:Er; [ | reflexivity ].
    cbn [negb orb].
    destruct (reach_mask w a n b t i i Hcw Hacc Ho Hm Hp (Hch eq_refl))
      as (x & y & Hx & Hsx & Hsy).
    unfold mask_params_unused in Hpu. rewrite forallb_forall in Hpu.
    specialize (Hpu _ Hp). cbv beta iota in Hpu.
    rewrite Nat.eqb_refl in Hpu. cbn [andb] in Hpu.
    assert (Hex : existsb
                    (fun '(x0, f0, y0) =>
                       field_eqb f0 known && s_sources S n x0
                       && s_sources S y0 b)
                    (f_constructor F) = true).
    { apply existsb_exists. exists (x, known, y). split; [ exact Hx | ].
      cbn beta iota. rewrite field_eqb_refl, Hsx, Hsy. reflexivity. }
    rewrite Hex in Hpu. exact Hpu.
Qed.

End Mask.

(* [dropped_reached_of_masked_statement] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v for the tables of the
   schedule. *)
Lemma sched_dropped_reached_of_masked (F : facts) (T : tables)
    (ap : apply_expr) :
  schedule_solution (fun _ => false) F T ->
  check_widgets_read_only F = true ->
  dropped_masked F T ap = true -> dropped_reached F T ap = true.
Proof.
  intros HL Hcw. unfold dropped_masked, dropped_reached.
  destruct (ap_callee ap) as [x0 | y0 | c0]; try (intros; reflexivity);
    intros H; rewrite forallb_forall in H |- *;
    intros [keep s1] Hin; specialize (H _ Hin); cbv beta iota in H |- *;
    destruct keep; try reflexivity; cbn [orb] in H |- *;
    destruct s1; try reflexivity;
    (destruct (negb (s_has_usage (solution_of_tables T) _)); [ reflexivity | ]);
    cbn [orb] in H |- *;
    unfold dropped_sites_ok in H; unfold poison_args_ok;
    rewrite forallb_forall in H |- *; intros [[f i] w] Hfw;
    specialize (H _ Hfw); cbv beta iota in H |- *;
    (destruct (node_eqb f _); [ | reflexivity ]); cbn [negb orb] in H |- *;
    (apply orb_true_iff in H as [H | H]; [ | exact H ]);
    exact (poison_argument_mask F T HL f i w Hcw Hfw H).
Qed.

(* With [Auto], [dropped_masked] gives [dropped_reached] at every call. *)
Lemma sched_masked_reached (u : unit_interface) (e : expr) (T : tables) :
  schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL. apply unit_calls_ok_mono. intros ap.
  exact (sched_dropped_reached_of_masked _ T ap HL
           (LP.traverse_widgets_read_only u e)).
Qed.

(* [poison_args_unused_of_sites_statement] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v for the tables of the
   schedule. *)
Lemma sched_poison_args_unused_of_sites (F : facts) (T : tables)
    (n : node) :
  schedule_solution (fun _ => false) F T ->
  check_widgets_read_only F = true ->
  dropped_sites_unused F T n = true -> poison_args_unused F T n = true.
Proof.
  intros HL Hcw H. unfold dropped_sites_unused in H.
  unfold poison_args_unused.
  rewrite forallb_forall in H |- *. intros [[f i] w] Hin.
  specialize (H _ Hin). cbv beta iota in H |- *.
  destruct (node_eqb f n); [ | reflexivity ]. cbn [negb orb] in H |- *.
  apply orb_true_iff in H as [H | H].
  - exact (site_unused_mask F T HL f i w Hcw Hin H).
  - exact H.
Qed.

Lemma sched_dropped_unused_reached_of_masked (F : facts) (T : tables)
    (ap : apply_expr) :
  schedule_solution (fun _ => false) F T ->
  check_widgets_read_only F = true ->
  dropped_unused_masked F T ap = true -> dropped_unused_reached F T ap = true.
Proof.
  intros HL Hcw. unfold dropped_unused_masked, dropped_unused_reached.
  destruct (ap_callee ap) as [x0 | y0 | c0]; try (intros; reflexivity);
    intros H; rewrite forallb_forall in H |- *;
    intros [keep s1] Hin; specialize (H _ Hin); cbv beta iota in H |- *;
    destruct keep; try reflexivity; cbn [orb] in H |- *;
    destruct s1; try reflexivity;
    (destruct (negb (s_has_usage (solution_of_tables T) _)); [ reflexivity | ]);
    cbn [orb] in H |- *;
    exact (sched_poison_args_unused_of_sites F T _ HL Hcw H).
Qed.

Lemma sched_masked_unused_reached (u : unit_interface) (e : expr)
    (T : tables) :
  schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
  unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_unused_reached (traverse_unit Auto u e) T) e = true.
Proof.
  intros HL. apply unit_calls_ok_mono. intros ap.
  exact (sched_dropped_unused_reached_of_masked _ T ap HL
           (LP.traverse_widgets_read_only u e)).
Qed.
